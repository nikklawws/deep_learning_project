"""Evaluate BGE and DINOv2 with separate indexes and Keras query-side fine-tuning."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import time

os.environ.setdefault('KERAS_BACKEND', 'torch')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import keras
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.stats import rankdata
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
import torch
from transformers import AutoModel, AutoTokenizer


SEED = 42
BGE = 'BAAI/bge-base-en-v1.5'
DINO = 'facebook/dinov2-small'
REVISIONS = {BGE: 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a',
             DINO: 'ed25f3a31f01632728cabb09d1542f84ab7b0056'}
INSTRUCTION = 'Represent this sentence for searching relevant passages: '
ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = Path('G:/.shortcut-targets-by-id/1mm2Ly4GlVcDdwREyMaWXnw9Mx7Ypr8NF/MultimodalRetrieval')
CONDITIONS = (
    'text_normal', 'text_typo', 'image_normal', 'image_corruption_1', 'image_corruption_2',
    'image_corruption_3', 'both_normal', 'both_typo_only', 'both_image_corruption_only',
    'both_typo_and_image_corruption', 'uncertain_normal', 'uncertain_typo_corruption',
    'uncertain_both_normal', 'uncertain_both_typo_corruption',
)
METRICS = [*(f'HIT@{k}' for k in (1, 3, 5, 10)), *(f'MRR@{k}' for k in (3, 5, 10))]


def read_inputs(root):
    dataset = root/'n10000_train_seed42'
    evaluation = root/'evaluation'
    articles = pd.read_parquet(dataset/'usable_articles.parquet').sort_values('article_id').reset_index(drop=True)
    links = pd.read_parquet(dataset/'usable_article_images.parquet').sort_values(['image_id', 'article_id'])
    tables = []
    for condition in CONDITIONS:
        path, = list(evaluation.rglob(f'{condition}.parquet'))
        table = pd.read_parquet(path).sort_values('record_id')
        assert table['condition'].eq(condition).all(), path
        tables.append(table)
    records = pd.concat(tables, ignore_index=True)
    assert records['record_id'].is_unique and records['answer_article_id'].isin(articles['article_id']).all()
    assert (records['query'].notna() | records['image_path'].notna()).all()
    return articles, links, records, dataset, evaluation


def pixel_input(path):
    if path.suffix.lower() == '.json':
        payload = json.loads(path.read_bytes())
        raw = base64.b64decode(payload['data'], validate=True)
        if payload.get('sha256') and hashlib.sha256(raw).hexdigest() != payload['sha256']:
            raise ValueError(f'Image checksum mismatch: {path}')
        source = BytesIO(raw)
    else:
        source = path
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image).convert('RGB')
        image = ImageOps.pad(image, (224, 224), method=Image.Resampling.BICUBIC, color=(124, 116, 104))
        return np.asarray(image).transpose(2, 0, 1).copy()


class Encoder(torch.nn.Module):
    def __init__(self, backbone, modality):
        super().__init__()
        self.backbone = backbone
        self.modality = modality
        if modality == 'image':
            self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, :, None, None])
            self.register_buffer('std', torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, inputs):
        if self.modality == 'text':
            out = self.backbone(input_ids=inputs[:, 0].long(), attention_mask=inputs[:, 1].long())
        else:
            pixels = (inputs.float() / 255 - self.mean) / self.std
            out = self.backbone(pixel_values=pixels)
        return torch.nn.functional.normalize(out.last_hidden_state[:, 0].float(), dim=-1)


class ContrastiveRetriever(keras.Model):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = keras.layers.TorchModuleWrapper(encoder)

    def call(self, inputs):
        query_inputs, positives = inputs
        embeddings = self.encoder(query_inputs)
        return keras.ops.matmul(embeddings, keras.ops.transpose(positives)) / .05


def tokenize(tokenizer, values, max_length):
    tokens = tokenizer(list(values), padding='longest', truncation=True, max_length=max_length, return_tensors='pt')
    return torch.stack((tokens['input_ids'], tokens['attention_mask']), dim=1)


def embedding_batch(encoder, tensor, device):
    with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == 'cuda', dtype=torch.float16):
        return encoder(tensor.to(device)).cpu().numpy()


def encode_batches(encoder, values, convert, device, batch_size):
    encoder.eval()
    return np.concatenate([embedding_batch(encoder, convert(values[i:i+batch_size]), device)
                           for i in range(0, len(values), batch_size)])


def save_npz(path, **arrays):
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, **arrays)
    tmp.replace(path)


def encoder_weights(model, modality, cache, device):
    backbone = AutoModel.from_pretrained(model, revision=REVISIONS[model], cache_dir=cache, use_safetensors=True)
    return Encoder(backbone, modality).to(device).eval()


def image_index(encoder, paths, output, device, batch_size, workers):
    chunks = []

    def read(path):
        try:
            return pixel_input(path)
        except (OSError, ValueError, Image.DecompressionBombError):
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(paths), 512):
            path = output/f'corpus_images_{start:05d}.npz'
            if not path.exists():
                images = list(pool.map(read, paths[start:start+512]))
                valid = np.array([start+i for i, image in enumerate(images) if image is not None], dtype=int)
                usable = [image for image in images if image is not None]
                features = (encode_batches(encoder, usable, lambda x: torch.from_numpy(np.stack(x)), device, batch_size)
                            if usable else np.zeros((0, encoder.backbone.config.hidden_size), dtype=np.float32))
                save_npz(path, valid=valid, features=features)
            with np.load(path) as chunk:
                chunks.append((chunk['valid'], chunk['features']))
            print(f'Image index: {min(start+512, len(paths))}/{len(paths)} scanned', flush=True)
    indices, embeddings = zip(*chunks)
    return np.concatenate(indices), np.concatenate(embeddings)


def visual_scores(features, gallery, links_i, links_a, n_articles, device):
    gallery = torch.as_tensor(gallery, device=device)
    result = []
    for start in range(0, len(features), 64):
        scores = (torch.as_tensor(features[start:start+64], device=device) @ gallery.T).cpu().numpy()
        for item in scores:
            articles = np.full(n_articles, -np.inf, dtype=np.float32)
            np.maximum.at(articles, links_a, item[links_i])
            result.append(articles)
    return np.stack(result)


def modality_ranks(text_scores, image_scores, target):
    def rrf(scores):
        finite = np.isfinite(scores)
        result = np.zeros(len(scores), dtype=np.float64)
        result[finite] = 1 / (60 + rankdata(-scores[finite], method='average'))
        return result

    if text_scores is None:
        scores = image_scores
    elif image_scores is None:
        scores = text_scores
    else:
        scores = rrf(text_scores) + rrf(image_scores)
    if not np.isfinite(scores[target]):
        return len(scores) + 1
    # Article IDs are sorted before indexing, so score ties have a fixed secondary key.
    return 1 + np.count_nonzero(scores > scores[target]) + np.count_nonzero(scores[:target] == scores[target])


def rank_records(rows, target_indices, text_scores, image_scores):
    return np.array([modality_ranks(text_scores.get(i), image_scores.get(i), target_indices[i]) for i in rows])


def summary(records, ranks):
    result = []
    for condition in (*CONDITIONS, 'all'):
        values = ranks if condition == 'all' else ranks[records['condition'].eq(condition)]
        values = values[values > 0]
        row = {}
        for k in (1, 3, 5, 10):
            row[f'HIT@{k}'] = 100 * np.mean(values <= k) if len(values) else np.nan
        for k in (3, 5, 10):
            row[f'MRR@{k}'] = 100 * np.mean(np.where(values <= k, 1 / values, 0)) if len(values) else np.nan
        result.append({'condition': condition, **row, 'queries': len(values)})
    return pd.DataFrame(result).set_index('condition')


def splits(records, protocol):
    groups = records['source_image_id'].fillna(records['answer_article_id'])
    if protocol == 'holdout':
        return list(GroupShuffleSplit(n_splits=1, test_size=.30, random_state=SEED).split(records, groups=groups))
    return list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(records, records['condition'], groups))


def train_encoder(encoder, modality, training, inputs, positives, convert, args, device, fold):
    encoder.backbone.requires_grad_(False)
    layer = encoder.backbone.encoder.layer[-1]
    layer.requires_grad_(True)
    keras.utils.set_random_seed(SEED + fold)
    order = np.random.default_rng(SEED + fold).permutation(training)

    class Batches(torch.utils.data.IterableDataset):
        def __len__(self):
            return sum(len(order[i:i+args.train_batch]) > 1 for i in range(0, len(order), args.train_batch))

        def __iter__(self):
            for start in range(0, len(order), args.train_batch):
                indices = order[start:start+args.train_batch]
                if len(indices) > 1:
                    x = convert([inputs[i] for i in indices]).to(device)
                    bank = torch.from_numpy(np.stack([positives[i] for i in indices])).to(device)
                    yield (x, bank), torch.arange(len(indices), device=device)

    probe = next(iter(Batches()))[0]
    model = ContrastiveRetriever(encoder)
    model(probe)
    count = sum(int(np.prod(weight.shape)) for weight in model.trainable_weights)
    assert count == sum(p.numel() for p in layer.parameters()), (count, modality)
    before = next(layer.parameters()).detach().clone()
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=args.learning_rate, weight_decay=.01),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), jit_compile=False)
    history = model.fit(torch.utils.data.DataLoader(Batches(), batch_size=None), epochs=args.epochs, verbose=2)
    assert not torch.equal(before, next(layer.parameters())), 'No encoder weight updated'
    print(f'{modality}: {count:,} trained weights, loss {history.history["loss"]}', flush=True)
    return encoder.eval(), history.history['loss']


def pick_training(records, indices, group_column, inputs, positives, *, exclude_joint=False):
    eligible = [i for i in indices if i in inputs and i in positives and
                (not exclude_joint or not records.iloc[i]['condition'].startswith('uncertain_both_'))]
    frame = records.loc[eligible].sort_values(['number_of_image_techniques', 'number_of_typos'], ascending=False)
    return frame.drop_duplicates(group_column).index.to_numpy()


def format_metric(value):
    return str(Decimal(str(round(float(value), 10))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))


def markdown_table(frame):
    columns = ["Condition", *METRICS, 'queries']
    lines = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---', *(['---:'] * 8)]) + ' |']
    for condition, row in frame.iterrows():
        metrics = ' | '.join(format_metric(row[k]) if pd.notna(row[k]) else '—' for k in METRICS)
        lines.append(f'| {condition} | {metrics} | {int(row["queries"])} |')
    return '\n'.join(lines)


def create_report(output):
    meta = json.loads((output/'run_metadata.json').read_text(encoding='utf-8'))
    one = pd.read_csv(output/'one_shot.csv', index_col=0)
    trained = pd.read_csv(output/'fine_tuned.csv', index_col=0)
    baseline = pd.read_csv(output/'one_shot_on_held_out.csv', index_col=0)
    protocol = ('five-fold stratified, group-aware cross-validation' if meta['protocol'] == 'cv'
                else 'a grouped 70/30 holdout')
    counts = trained['queries'].to_dict()
    groups = {'text': ['text_normal', 'text_typo'], 'image': list(CONDITIONS[2:6]), 'hybrid': list(CONDITIONS[6:])}
    lines = []
    for group, conditions in groups.items():
        weights = trained.loc[conditions, 'queries']
        if weights.sum():
            delta = ((trained.loc[conditions, 'MRR@10'] - baseline.loc[conditions, 'MRR@10']) * weights).sum() / weights.sum()
            lines.append(f'- {group.capitalize()} MRR@10 change on held-out records was {delta:+.2f} percentage points.')
    differences = '\n'.join(lines)
    same = '' if meta['protocol'] == 'cv' else '\n### One-shot on the same held-out split\n\n' + markdown_table(baseline) + '\n'
    report = f'''# BGE and DINOv2 retrieval experiment

## Objective and hypothesis

Test whether independent text and image representations can support article retrieval on the same benchmark used to evaluate a shared-space approach. BGE retrieves from text and DINOv2 retrieves from images. Hybrid queries use both ranked lists.

## Dataset and protocol

The article and image-link Parquets define {meta['articles']:,} candidate articles. The 14 evaluation Parquets supply {meta['queries']:,} test records and their target IDs. Image bytes come from the paths referenced by those Parquets. The gallery includes {meta['gallery']:,} encoded source images. {meta['gallery_unreadable']:,} source images could not be decoded or opened. The candidate articles remain in the index, and absent image evidence contributes zero visual reciprocal-rank score.

One-shot means inference with both pretrained encoders before training. BGE encodes the article title followed by the article text, capped at 256 tokens total, and uses the recommended retrieval instruction on query text. DINOv2 encodes padded 224 × 224 RGB images. The article image score is the highest cosine similarity over its linked images. Hybrid scoring adds the two reciprocal-rank lists with equal weight and rank constant 60. Equal modality scores receive the same average rank for fusion, and final ties are ordered by article ID.

Fine-tuned results use {protocol}. Each fold starts from the original weights. Keras trains the last transformer block of each query encoder for {meta['epochs']} epoch(s) with AdamW at {meta['learning_rate']:g} and batch size {meta['train_batch']}. Positive targets are fixed pretrained article embeddings or clean source-image embeddings. Other examples in the batch provide negatives. The two joint-only conditions are excluded from text training because their text is deliberately ambiguous. Held-out query labels are excluded from training, shared source images stay in the same split, and both catalog indexes and the fusion rule stay fixed. Each tested query has one gold article.

## Results

All HIT and MRR values are percentages. MRR@k gives a query zero credit when the gold article falls below rank k. The `all` row weights every query equally.

### One-shot

{markdown_table(one)}

### Fine-tuned results on held-out records

{markdown_table(trained)}
{same}
## Interpretation

On the same {counts['all']:,} held-out records, primary MRR@3 went from {format_metric(baseline.loc['all', 'MRR@3'])}% to {format_metric(trained.loc['all', 'MRR@3'])}%. Fine-tuning changed overall HIT@1 by {trained.loc['all', 'HIT@1']-baseline.loc['all', 'HIT@1']:+.2f} percentage points and MRR@10 by {trained.loc['all', 'MRR@10']-baseline.loc['all', 'MRR@10']:+.2f} points.

{differences}

Across the three corrupted image-only conditions, the number of correct first choices changed from {round((baseline.iloc[3:6]['HIT@1'] * baseline.iloc[3:6]['queries']).sum()/100)} to {round((trained.iloc[3:6]['HIT@1'] * trained.iloc[3:6]['queries']).sum()/100)}. Text-only HIT@1 changed from {baseline.loc['text_normal','HIT@1']:.2f}% to {trained.loc['text_normal','HIT@1']:.2f}% for clean questions and from {baseline.loc['text_typo','HIT@1']:.2f}% to {trained.loc['text_typo','HIT@1']:.2f}% for typo questions.

The 1,200 image-only records account for 60% of the full benchmark. Clean queries can match the indexed source image directly. One-shot HIT@1 was {one.loc['image_normal','HIT@1']:.2f}% on clean images and {one.loc['image_corruption_3','HIT@1']:.2f}% on images with three corruptions. The conditions use different examples, so this gap also reflects differences between the examples.

The four uncertain conditions use images linked to multiple articles. In the two `uncertain_both_*` conditions the text is also ambiguous. One-shot HIT@1 was {one.loc['uncertain_both_normal','HIT@1']:.2f}% on clean joint-only pairs and {one.loc['uncertain_both_typo_corruption','HIT@1']:.2f}% on altered pairs. Scores there measure whether rank fusion selects the intended article. They do not prove that both inputs were necessary for each individual prediction.

Compare with UniVL-DR and the project model using matching record IDs, gallery coverage, and aggregation. The illustrative table supplied for formatting covers 1,800 records. This evaluation includes four additional shared-image conditions. A head-to-head claim needs matched scores for those runs.

## Reproducibility

The reference run enabled deterministic algorithms in warning mode. PyTorch warned that the CUDA attention backward pass may be nondeterministic. A fresh training run can therefore vary slightly even with the same seed. Pillow emitted size and TIFF read warnings during decoding. The gallery count above reflects the images that produced embeddings.

The run used seed {meta['seed']}, Python {meta['python']}, Keras {meta['keras']} with the PyTorch {meta['torch']} backend, and `{meta['device']}`. BGE revision `{meta['bge_revision']}` and DINOv2 revision `{meta['dino_revision']}` are pinned in the script. The run writes caches, fold checkpoints, CSV summaries, and per-query ranks under the local output directory. Mounted dataset and query files are read-only.

```bash
python -m pip install keras==3.12.0 transformers==4.57.6 pandas==3.1.2 pyarrow==26.0.1 Pillow==13.0.0 numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0
python RunBGEExperiment.py --data-root /path/to/MultimodalRetrieval --output ./BGEExperiment --protocol {meta['protocol']}
```

Seed 42 determines the split. Each training run uses 42 plus the one-based fold number for shuffling and Keras randomness. Query text is capped at 64 tokens including the instruction. Both encoders use normalized first-token embeddings. The contrastive loss uses temperature 0.05 and AdamW weight decay 0.01. Within a training fold, each image source contributes at most one example, prioritizing higher corruption counts.

Install a PyTorch 2.8 build suited to the local CUDA environment before running the commands. On Kaggle, first attach the corpus and evaluation files under the expected folder layout and set `--output` to a directory under `/kaggle/working`. Use a fresh output directory when changing input bytes or preprocessing. Fold checkpoints contain predictions, losses and timings. To retrain, use a fresh output directory or move the fold checkpoints aside.

[BGE model card](https://huggingface.co/BAAI/bge-base-en-v1.5), [DINOv2 model card](https://huggingface.co/facebook/dinov2-small), and [Keras TorchModuleWrapper](https://keras.io/api/layers/backend_specific_layers/torch_module_wrapper/).
'''
    (ROOT/'BGEExperiment.md').write_text(report, encoding='utf-8')
    source = Path(__file__).read_text(encoding='utf-8').split("\nif __name__ == '__main__':", 1)[0]
    # Keep presentation code out of the notebook so cells can execute without __file__.
    source = source[:source.index('def markdown_table')] + source[source.index('\ndef main(argv=None):'):]
    source = source.replace("ROOT = Path(__file__).resolve().parent", "ROOT = Path.cwd()")
    source = source.replace("    parser.add_argument('--report-only', action='store_true')\n", "")
    source = source.replace("    if args.report_only:\n        create_report(output)\n        return\n", "")
    source = source.split("    if '__file__' in globals():")[0]
    cuts = [0] + [source.index(marker) for marker in ('def read_inputs', 'class Encoder', 'def image_index',
            'def modality_ranks', 'def splits', 'def main(argv=None):')] + [len(source)]
    notes = [
        '## Environment and settings\n\nUse a fresh kernel so Keras selects its PyTorch backend. The model revisions, seed and condition order are fixed here.',
        '## Read the Parquets\n\nLoad the article catalog, image links and evaluation rows. Decode the referenced image bytes and preserve aspect ratio with padding.',
        '## Separate encoders\n\nBGE encodes text and DINOv2 encodes images. Their vectors are compared only within each modality. The Keras model returns a matrix of query-to-positive logits.',
        '## Image gallery\n\nIndex in resumable blocks of 512. Assign each article the maximum similarity among its linked images.',
        '## Ranking and metrics\n\nFor hybrid queries, add reciprocal ranks from the two lists. HIT counts successes and MRR discounts lower-ranked successes. Both are averaged over queries.',
        '## Held-out evaluation\n\nKeep shared images together across splits. Train each final query block with Keras using other batch members as negatives. The gallery stays fixed.',
        '## Run logic\n\nScore the pretrained models first. Then initialize fresh encoders for each fold and save the predictions for that fold’s test records.',
    ]
    headings = [
        ('# BGE and DINOv2 article retrieval\n\nThis notebook contains the implementation and the measured results. Install the dependencies in the Markdown report before executing the code.' , ''),
        *((note, source[a:b].rstrip() + '\n') for note, a, b in zip(notes, cuts, cuts[1:])),
        ('## Reproduce the run\n\nSet the paths to your dataset and local output directory before running this cell.',
         f"RUN_EXPERIMENT = False\nif RUN_EXPERIMENT:\n    main(['--data-root', str(DEFAULT_DATA), '--output', './BGEExperiment', '--protocol', '{meta['protocol']}'])\n"),
        (report, ''),
    ]
    cells = []
    for n, (heading, code) in enumerate(headings):
        cells.append({'cell_type': 'markdown', 'id': f'notes-{n}', 'metadata': {}, 'source': heading.splitlines(keepends=True)})
        if code:
            cells.append({'cell_type': 'code', 'id': f'code-{n}', 'metadata': {}, 'execution_count': None,
                          'outputs': [], 'source': code.splitlines(keepends=True)})
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                'nbformat': 4, 'nbformat_minor': 5}
    (ROOT/'BGEExperiment.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=ROOT/'BGEExperiment')
    parser.add_argument('--protocol', choices=('cv', 'holdout'), default='cv')
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--text-batch', type=int, default=32)
    parser.add_argument('--image-batch', type=int, default=48)
    parser.add_argument('--train-batch', type=int, default=16)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.is_relative_to(args.data_root.resolve()) or output.anchor.casefold() == 'g:\\':
        parser.error('Output must be outside the mounted Drive and source directory')
    output.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        create_report(output)
        return
    cache = output/'weights'
    if keras.backend.backend() != 'torch':
        parser.error('Set KERAS_BACKEND=torch before importing Keras')
    keras.utils.set_random_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.set_float32_matmul_precision('high')
    torch.use_deterministic_algorithms(True, warn_only=True)
    print(f'Keras {keras.__version__}, backend {keras.backend.backend()}, torch {torch.__version__}, device {device}', flush=True)
    started = time.monotonic()
    articles, links, records, dataset, evaluation = read_inputs(args.data_root)
    article_indices = {aid: i for i, aid in enumerate(articles.article_id)}
    targets = records['answer_article_id'].map(article_indices).to_numpy()
    image_rows = links.drop_duplicates('image_id').reset_index(drop=True)
    digest = hashlib.sha256()
    digest.update(json.dumps(REVISIONS, sort_keys=True).encode())
    for values in (articles[['article_id', 'title', 'text']], image_rows[['image_id', 'relative_path']],
                   records[['record_id', 'query', 'image_path', 'answer_article_id']]):
        digest.update(pd.util.hash_pandas_object(values, index=False).to_numpy().tobytes())
    fingerprint = digest.hexdigest()[:16]
    embeddings = output/f'embeddings_{fingerprint}'
    embeddings.mkdir(exist_ok=True)
    text_inputs = {i: INSTRUCTION + q for i, q in records['query'].dropna().items() if str(q).strip()}
    image_paths = {i: evaluation/p for i, p in records['image_path'].dropna().items()}
    tokenizer = AutoTokenizer.from_pretrained(BGE, revision=REVISIONS[BGE], cache_dir=cache)
    bge = encoder_weights(BGE, 'text', cache, device)
    bge_revision = bge.backbone.config._commit_hash
    text_path = embeddings/'article_text.npz'
    if not text_path.exists():
        passages = [(str(title) + '\n' + str(body))[:5000] for title, body in zip(articles.title, articles.text)]
        parts = []
        for pos in range(0, len(passages), 512):
            path = embeddings/f'articles_{pos:05d}.npz'
            if not path.exists():
                save_npz(path, features=encode_batches(bge, passages[pos:pos+512], lambda x: tokenize(tokenizer, x, 256), device, args.text_batch))
            with np.load(path) as chunk:
                parts.append(chunk['features'])
            print(f'Text index: {min(pos+512,len(passages))}/{len(passages)}', flush=True)
        save_npz(text_path, features=np.concatenate(parts))
    with np.load(text_path) as data:
        documents = data['features']
    text_ids = list(text_inputs)
    baseline_text = dict(zip(text_ids, encode_batches(bge, list(text_inputs.values()), lambda x: tokenize(tokenizer, x, 64), device, args.text_batch) @ documents.T))
    del bge
    dino = encoder_weights(DINO, 'image', cache, device)
    dino_revision = dino.backbone.config._commit_hash
    valid, gallery = image_index(dino, [dataset/p for p in image_rows.relative_path], embeddings, device, args.image_batch, args.workers)
    image_indices = {image_rows.iloc[original].image_id: position for position, original in enumerate(valid)}
    links = links[links.image_id.isin(image_indices) & links.article_id.isin(article_indices)]
    links_i = links.image_id.map(image_indices).to_numpy()
    links_a = links.article_id.map(article_indices).to_numpy()
    pixel_path = embeddings/'evaluation_pixels.npz'
    if not pixel_path.exists():
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pixels = np.stack(list(pool.map(pixel_input, image_paths.values())))
        save_npz(pixel_path, pixels=pixels)
    with np.load(pixel_path) as data:
        image_inputs = dict(zip(image_paths, data['pixels']))
    to_pixels = lambda x: torch.from_numpy(np.stack(x))
    baseline_images = dict(zip(image_inputs, visual_scores(
        encode_batches(dino, list(image_inputs.values()), to_pixels, device, args.image_batch),
        gallery, links_i, links_a, len(articles), device)))
    del dino
    baseline = rank_records(range(len(records)), targets, baseline_text, baseline_images)
    baseline_table = summary(records, baseline)
    baseline_table.to_csv(output/'one_shot.csv')
    print('\nOne-shot\n' + baseline_table.to_string(float_format=format_metric), flush=True)
    metadata = {'seed': SEED, 'articles': len(articles), 'queries': len(records), 'gallery': len(valid),
                'gallery_unreadable': len(image_rows)-len(valid), 'device': str(device), 'keras': keras.__version__,
                'torch': str(torch.__version__), 'bge_revision': bge_revision, 'dino_revision': dino_revision,
                'baseline_seconds': time.monotonic()-started, 'fingerprint': fingerprint, 'python': platform.python_version()}
    (output/'baseline_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    if args.baseline_only:
        return
    text_positives = {i: documents[targets[i]] for i in text_inputs}
    image_positives = {i: gallery[image_indices[source]] for i, source in records.source_image_id.items()
                       if i in image_inputs and source in image_indices}
    tuned = np.zeros(len(records), dtype=int)
    fold_ids = np.zeros(len(records), dtype=int)
    ablations = {}
    fold_root = output / f'{args.protocol}_{fingerprint}_e{args.epochs}_b{args.train_batch}_lr{args.learning_rate}'
    fold_root.mkdir(exist_ok=True)
    split_groups = records.source_image_id.fillna(records.answer_article_id)
    for fold, (train, test) in enumerate(splits(records, args.protocol), 1):
        assert not set(split_groups.iloc[train]) & set(split_groups.iloc[test])
        assert not set(records.answer_article_id.iloc[train]) & set(records.answer_article_id.iloc[test])
        checkpoint = fold_root/f'fold_{fold}.npz'
        if checkpoint.exists():
            with np.load(checkpoint) as saved:
                assert np.array_equal(saved['test'], test)
                tuned[test] = saved['ranks']
                ablations[str(fold)] = {'text_loss': saved['text_loss'].tolist(), 'image_loss': saved['image_loss'].tolist(),
                                        'seconds': float(saved['seconds'])}
        else:
            fold_start = time.monotonic()
            text_train = pick_training(records, train, 'answer_article_id', text_inputs, text_positives, exclude_joint=True)
            image_train = pick_training(records, train, 'source_image_id', image_inputs, image_positives)
            print(f'Fold {fold}: {len(text_train)} text and {len(image_train)} image training examples; {len(test)} held out', flush=True)
            encoder, text_loss = train_encoder(encoder_weights(BGE, 'text', cache, device), 'text', text_train,
                                               text_inputs, text_positives, lambda x: tokenize(tokenizer, x, 64), args, device, fold)
            ids = [i for i in test if i in text_inputs]
            text_scores = dict(zip(ids, encode_batches(encoder, [text_inputs[i] for i in ids], lambda x: tokenize(tokenizer, x, 64), device, args.text_batch) @ documents.T))
            del encoder
            encoder, image_loss = train_encoder(encoder_weights(DINO, 'image', cache, device), 'image', image_train,
                                                image_inputs, image_positives, to_pixels, args, device, fold)
            ids = [i for i in test if i in image_inputs]
            image_scores = dict(zip(ids, visual_scores(encode_batches(encoder, [image_inputs[i] for i in ids], to_pixels, device, args.image_batch),
                                                        gallery, links_i, links_a, len(articles), device)))
            del encoder
            tuned[test] = rank_records(test, targets, text_scores, image_scores)
            seconds = time.monotonic() - fold_start
            save_npz(checkpoint, test=test, ranks=tuned[test], text_loss=text_loss, image_loss=image_loss, seconds=seconds)
            ablations[str(fold)] = {'text_loss': text_loss, 'image_loss': image_loss, 'seconds': seconds}
        fold_ids[test] = fold
    selected = tuned > 0
    comparison = summary(records.loc[selected], baseline[selected])
    trained = summary(records, tuned)
    trained.to_csv(output/'fine_tuned.csv')
    comparison.to_csv(output/'one_shot_on_held_out.csv')
    records[['record_id', 'condition', 'answer_article_id']].assign(
        fold=fold_ids, one_shot_rank=baseline, fine_tuned_rank=np.where(selected, tuned, np.nan)
    ).to_parquet(output/'ranks.parquet', index=False)
    metadata.update(protocol=args.protocol, folds=ablations, epochs=args.epochs, train_batch=args.train_batch,
                    learning_rate=args.learning_rate, total_seconds=time.monotonic()-started)
    (output/'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('\nFine-tuned (held out)\n' + trained.to_string(float_format=format_metric), flush=True)
    if '__file__' in globals():
        create_report(output)


if __name__ == '__main__':
    main()
