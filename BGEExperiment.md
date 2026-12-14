# BGE and DINOv2 retrieval experiment

## Objective and hypothesis

Test whether independent text and image representations can support article retrieval on the same benchmark used to evaluate a shared-space approach. BGE retrieves from text and DINOv2 retrieves from images. Hybrid queries use both ranked lists.

## Dataset and protocol

The article and image-link Parquets define 9,894 candidate articles. The 14 evaluation Parquets supply 2,000 test records and their target IDs. Image bytes come from the paths referenced by those Parquets. The gallery includes 28,198 encoded source images. 0 source images could not be decoded or opened. The candidate articles remain in the index, and absent image evidence contributes zero visual reciprocal-rank score.

One-shot means inference with both pretrained encoders before training. BGE encodes the article title followed by the article text, capped at 256 tokens total, and uses the recommended retrieval instruction on query text. DINOv2 encodes padded 224 × 224 RGB images. The article image score is the highest cosine similarity over its linked images. Hybrid scoring adds the two reciprocal-rank lists with equal weight and rank constant 60. Equal modality scores receive the same average rank for fusion, and final ties are ordered by article ID.

Fine-tuned results use five-fold stratified, group-aware cross-validation. Each fold starts from the original weights. Keras trains the last transformer block of each query encoder for 1 epoch(s) with AdamW at 2e-05 and batch size 16. Positive targets are fixed pretrained article embeddings or clean source-image embeddings. Other examples in the batch provide negatives. The two joint-only conditions are excluded from text training because their text is deliberately ambiguous. Held-out query labels are excluded from training, shared source images stay in the same split, and both catalog indexes and the fusion rule stay fixed. Each tested query has one gold article.

## Results

All HIT and MRR values are percentages. MRR@k gives a query zero credit when the gold article falls below rank k. The `all` row weights every query equally.

### One-shot

| Condition | HIT@1 | HIT@3 | HIT@5 | HIT@10 | MRR@3 | MRR@5 | MRR@10 | queries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| text_normal | 85.00 | 93.00 | 96.00 | 98.00 | 88.50 | 89.15 | 89.40 | 100 |
| text_typo | 74.00 | 85.00 | 87.00 | 92.00 | 79.17 | 79.57 | 80.29 | 100 |
| image_normal | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 300 |
| image_corruption_1 | 94.00 | 95.33 | 96.33 | 97.33 | 94.61 | 94.84 | 94.99 | 300 |
| image_corruption_2 | 86.33 | 89.33 | 90.33 | 92.67 | 87.67 | 87.90 | 88.21 | 300 |
| image_corruption_3 | 80.00 | 84.67 | 87.00 | 89.33 | 82.00 | 82.55 | 82.85 | 300 |
| both_normal | 97.00 | 98.00 | 99.00 | 99.00 | 97.50 | 97.75 | 97.75 | 100 |
| both_typo_only | 95.00 | 99.00 | 99.00 | 100.00 | 96.83 | 96.83 | 97.00 | 100 |
| both_image_corruption_only | 98.00 | 99.00 | 100.00 | 100.00 | 98.50 | 98.75 | 98.75 | 100 |
| both_typo_and_image_corruption | 96.00 | 99.00 | 99.00 | 100.00 | 97.33 | 97.33 | 97.46 | 100 |
| uncertain_normal | 94.00 | 100.00 | 100.00 | 100.00 | 96.67 | 96.67 | 96.67 | 50 |
| uncertain_typo_corruption | 90.00 | 96.00 | 98.00 | 100.00 | 92.67 | 93.07 | 93.35 | 50 |
| uncertain_both_normal | 50.00 | 80.00 | 96.00 | 100.00 | 62.67 | 66.67 | 67.25 | 50 |
| uncertain_both_typo_corruption | 42.00 | 72.00 | 84.00 | 94.00 | 53.67 | 56.57 | 57.69 | 50 |
| all | 88.20 | 92.75 | 94.50 | 96.20 | 90.18 | 90.59 | 90.81 | 2000 |

### Fine-tuned results on held-out records

| Condition | HIT@1 | HIT@3 | HIT@5 | HIT@10 | MRR@3 | MRR@5 | MRR@10 | queries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| text_normal | 86.00 | 94.00 | 96.00 | 98.00 | 89.33 | 89.78 | 90.04 | 100 |
| text_typo | 73.00 | 85.00 | 88.00 | 92.00 | 78.50 | 79.15 | 79.71 | 100 |
| image_normal | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 300 |
| image_corruption_1 | 96.67 | 98.00 | 98.33 | 98.67 | 97.17 | 97.25 | 97.30 | 300 |
| image_corruption_2 | 91.00 | 93.00 | 94.00 | 95.33 | 91.83 | 92.05 | 92.24 | 300 |
| image_corruption_3 | 83.33 | 89.67 | 91.00 | 94.00 | 86.17 | 86.50 | 86.94 | 300 |
| both_normal | 97.00 | 98.00 | 99.00 | 99.00 | 97.50 | 97.75 | 97.75 | 100 |
| both_typo_only | 96.00 | 98.00 | 99.00 | 100.00 | 97.00 | 97.20 | 97.31 | 100 |
| both_image_corruption_only | 99.00 | 100.00 | 100.00 | 100.00 | 99.50 | 99.50 | 99.50 | 100 |
| both_typo_and_image_corruption | 96.00 | 99.00 | 99.00 | 100.00 | 97.33 | 97.33 | 97.46 | 100 |
| uncertain_normal | 94.00 | 100.00 | 100.00 | 100.00 | 97.00 | 97.00 | 97.00 | 50 |
| uncertain_typo_corruption | 94.00 | 100.00 | 100.00 | 100.00 | 97.00 | 97.00 | 97.00 | 50 |
| uncertain_both_normal | 52.00 | 80.00 | 96.00 | 100.00 | 64.00 | 67.70 | 68.32 | 50 |
| uncertain_both_typo_corruption | 50.00 | 78.00 | 86.00 | 92.00 | 61.67 | 63.47 | 64.16 | 50 |
| all | 90.25 | 94.75 | 96.10 | 97.45 | 92.23 | 92.54 | 92.72 | 2000 |

## Interpretation

On the same 2,000 held-out records, primary MRR@3 went from 90.18% to 92.23%. Fine-tuning changed overall HIT@1 by +2.05 percentage points and MRR@10 by +1.91 points.

- Text MRR@10 change on held-out records was +0.03 percentage points.
- Image MRR@10 change on held-out records was +2.61 percentage points.
- Hybrid MRR@10 change on held-out records was +1.14 percentage points.

Across the three corrupted image-only conditions, the number of correct first choices changed from 781 to 813. Text-only HIT@1 changed from 85.00% to 86.00% for clean questions and from 74.00% to 73.00% for typo questions.

The 1,200 image-only records account for 60% of the full benchmark. Clean queries can match the indexed source image directly. One-shot HIT@1 was 100.00% on clean images and 80.00% on images with three corruptions. The conditions use different examples, so this gap also reflects differences between the examples.

The four uncertain conditions use images linked to multiple articles. In the two `uncertain_both_*` conditions the text is also ambiguous. One-shot HIT@1 was 50.00% on clean joint-only pairs and 42.00% on altered pairs. Scores there measure whether rank fusion selects the intended article. They do not prove that both inputs were necessary for each individual prediction.

Compare with UniVL-DR and the project model using matching record IDs, gallery coverage, and aggregation. The illustrative table supplied for formatting covers 1,800 records. This evaluation includes four additional shared-image conditions. A head-to-head claim needs matched scores for those runs.

## Reproducibility

The reference run enabled deterministic algorithms in warning mode. PyTorch warned that the CUDA attention backward pass may be nondeterministic. A fresh training run can therefore vary slightly even with the same seed. Pillow emitted size and TIFF read warnings during decoding. The gallery count above reflects the images that produced embeddings.

The run used seed 42, Python 3.13.17, Keras 3.12.0 with the PyTorch 2.8.0+cu128 backend, and `cuda`. BGE revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` and DINOv2 revision `ed25f3a31f01632728cabb09d1542f84ab7b0056` are pinned in the script. The run writes caches, fold checkpoints, CSV summaries, and per-query ranks under the local output directory. Mounted dataset and query files are read-only.

```bash
python -m pip install keras==3.12.0 transformers==4.57.6 pandas==3.1.2 pyarrow==26.0.1 Pillow==13.0.0 numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0
python RunBGEExperiment.py --data-root /path/to/MultimodalRetrieval --output ./BGEExperiment --protocol cv
```

Seed 42 determines the split. Each training run uses 42 plus the one-based fold number for shuffling and Keras randomness. Query text is capped at 64 tokens including the instruction. Both encoders use normalized first-token embeddings. The contrastive loss uses temperature 0.05 and AdamW weight decay 0.01. Within a training fold, each image source contributes at most one example, prioritizing higher corruption counts.

Install a PyTorch 2.8 build suited to the local CUDA environment before running the commands. On Kaggle, first attach the corpus and evaluation files under the expected folder layout and set `--output` to a directory under `/kaggle/working`. Use a fresh output directory when changing input bytes or preprocessing. Fold checkpoints contain predictions, losses and timings. To retrain, use a fresh output directory or move the fold checkpoints aside.

[BGE model card](https://huggingface.co/BAAI/bge-base-en-v1.5), [DINOv2 model card](https://huggingface.co/facebook/dinov2-small), and [Keras TorchModuleWrapper](https://keras.io/api/layers/backend_specific_layers/torch_module_wrapper/).
