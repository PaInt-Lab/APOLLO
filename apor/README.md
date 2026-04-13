# APOR

APOR is the benchmark and experimentation side of this repository. It contains our dataset handling, preprocessing pipeline, model runners, evaluation scripts, and synthetic data generation utilities.

This is the part of the repository you should use if you want to:

- run one of our supported models on APOR-format data
- compare prediction outputs across user profiles
- evaluate partial-scene completion
- inspect abstention behavior
- regenerate metrics from stored predictions

The currently documented workflows are:

- **PEM**
- **data generation**

## What Is In This Folder

```text
apor/
├── README.md
├── docs/
├── data/
├── models/
├── preprocess/
├── evaluation/
├── generate_data/
├── utils/
└── pipeline.py
```

## Main Components

| Path             | Role                                               |
| ---------------- | -------------------------------------------------- |
| `pipeline.py`    | Main orchestration entrypoint                      |
| `preprocess/`    | Dataset filtering and model-specific preprocessing |
| `models/`        | Model runners                                      |
| `evaluation/`    | Metrics computation                                |
| `generate_data/` | Synthetic data generation                          |
| `utils/`         | Shared helpers                                     |
| `data/`          | Local datasets and catalog files                   |
| `results/`       | Generated outputs                                  |

## Data

APOR expects the dataset files to be placed locally under `data/`.

Download the APOR data from:

- [APOR dataset link]()

Then place the files in:

```text
apor/data/
```

In practice, this folder usually contains:

- furniture catalog files
- object catalog files
- profile definitions
- one or more generated arrangement datasets such as `007_gemma-27b_placements_25_10_reduced40_unplaced/`

## Quick Start

The simplest documented workflows currently available are:

See:

- [PEM guide](./docs/PEM.md)
- [generate_data guide](./docs/generate_data.md)

Documentation planned next:

- `ContextSortLM`
- `ContextSortLM with full abstention`
- `router`
- `results presentation`

## Typical APOR Workflow

At a high level, APOR runs in four stages:

1. Filter the raw user JSON dataset.
2. Preprocess it into model-ready scenarios.
3. Run the chosen model.
4. Evaluate the predictions.

The main entrypoint for this is:

```bash
python pipeline.py ...
```

## Example

Example PEM run:

```bash
python pipeline.py \
  --dataset ./data/007_gemma-27b_placements_25_10_reduced40_unplaced \
  --profiles Room Frequency \
  --num_arr 6 \
  --models PEM \
  --steps filter preprocess run eval \
  --out ./results \
  --seed 42 \
  --no-with_errs
```

This will create outputs under:

```text
results/
├── filtered/
└── PEM/
```

## Docs

The model and workflow guides live in:

- [docs/README.md](./docs/README.md)

Current available doc:

- [PEM](./docs/PEM.md)
- [generate_data](./docs/generate_data.md)
