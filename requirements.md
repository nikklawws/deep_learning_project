# Benchmark generation requirements

## Runtime

The benchmark was generated with Python **3.13.17** and Ollama **0.40.21**. Use this command inside a virtual environment.

```bash
python -m pip install pandas==3.1.2 pyarrow==26.0.1 Pillow==13.0.0 numpy==2.5.5 ollama==0.6.5
```

The generator uses SQLite's FTS5 extension for its local retrieval shortlist. Check its availability with this command.

```bash
python -c "import sqlite3; sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE test USING fts5(text)')"
```

## Local models

Run the Ollama server on `localhost:11434` and download both models.

```bash
ollama pull qwen3:14b
ollama pull qwen2.5vl:7b
```

`qwen3:14b` generates the questions. `qwen2.5vl:7b` is used for optional image captions. The current startup check expects both models to be installed, including when captions are skipped. The released benchmark used `--skip-vision`.

## Dataset and paths

- Place `usable_articles.parquet` and `usable_article_images.parquet` beside `GenerateBenchmark.py`, or change `DATASET_ROOT` in the script.
- Set `SOURCE_ROOT` in `GenerateBenchmark.py` to the root of your copy of the `n10000_train_seed42` dataset. The generator resolves the image links from the Parquet file relative to this root.
- The generator reads the source dataset and writes outputs to the local `Benchmark/` directory. Run it from a location with enough storage for the clean image copies, corrupted images, records, and checkpoints.

## Run

Use this command to start a new benchmark in an empty output directory.

```bash
python GenerateBenchmark.py --skip-vision
```

Use this command to resume from the saved checkpoint.

```bash
python GenerateBenchmark.py --resume --skip-vision
```

Generation uses seed 42. For the exact released wording, use the released records. Five questions were repaired manually after automated drafting failed validation. The separate Google Drive publication and image-JSON merge scripts are optional and are only used to package an already generated benchmark.

## Shared-image extension and text corrections

`ReviseBenchmark.py` uses the generated base benchmark and its `Benchmark/.staging/selection_manifest.json` to avoid reusing target articles. It reuses the same Python packages, source data, and local Ollama text model. The checked-in repair rules cover the two confirmed text-only ambiguities.

```bash
python ReviseBenchmark.py --repairs-only --evaluation "path/to/evaluation"
python ReviseBenchmark.py --generate
python ReviseBenchmark.py --prepare-images
python ReviseBenchmark.py --publish-shared --evaluation "path/to/evaluation"
```

Rerun `--generate` to resume from saved questions in `Benchmark/.staging/revision/`. `--prepare-images` reads the existing source images, and `--publish-shared` exports the completed conditions and updates the guides. Use the same `n10000_train_seed42` layout beside the evaluation folder for the clean-source references in the published files. The model review screens likely competing articles. A complete semantic review of every possible answer remains separate.

## Joint-only shared-image split

`GenerateJointBenchmark.py` reads the complete prior shared-image release in `Benchmark/shared_evaluation/` and produces the four-condition split in `Benchmark/joint_evaluation/`. It uses seed 42, SQLite FTS5, and the same dependencies as the benchmark generator. This step uses exact corpus phrase matching and existing images, with no model requests or image re-encoding.

```bash
python GenerateJointBenchmark.py
python GenerateJointBenchmark.py --evaluation "path/to/evaluation"
```

The first command stages and verifies the four 50-record conditions locally. The second also updates the mounted release and its guides. Keep the 100-record source-condition exports in `Benchmark/shared_evaluation/` as the input archive. The Drive layout after the split is the final release.

## BGE and DINOv2 retrieval experiment

Use Python 3.13 and a separate environment with PyTorch 2.8 and Keras 3.12. The local Windows run uses the CUDA 12.8 PyTorch build for Keras. Select the corresponding PyTorch build for your hardware.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install keras==3.12.0 transformers==4.57.6 pandas==3.1.2 pyarrow==26.0.1 Pillow==13.0.0 numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0
python RunBGEExperiment.py --data-root /path/to/MultimodalRetrieval --output ./BGEExperiment --protocol cv
```

Point `--data-root` at the directory containing `n10000_train_seed42/` and `evaluation/`. The experiment reads their Parquets and the image bytes referenced by them. It downloads the two pinned models and keeps weights, embeddings, fold checkpoints, and metrics under `--output`. Use `--baseline-only` for the one-shot run or `--protocol holdout` for the grouped 70/30 alternative. The report and notebook are generated after the full run finishes.
