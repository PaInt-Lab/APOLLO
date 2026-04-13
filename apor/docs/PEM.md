# PEM

This page documents how to run **PEM** inside APOR.

PEM is the personalized embedding-based model currently exposed in this repository under:

```text
models/PEM/run_PEM.py
```

## What PEM Does

PEM predicts object placements from:

- the current partial arrangement
- previous arrangements from the same user and environment
- the set of candidate surfaces available in that environment

In the APOR pipeline, PEM is run on APOR-format scenarios produced by the preprocessing stage.

## Prerequisites

Before running PEM, make sure that:

1. you are inside the `apor/` directory
2. your Python environment contains the required dependencies
3. the dataset has been downloaded and placed in `data/`

Recommended shell location:

```bash
cd /path/to/abstention-personalized-obj-rearrangement/apor
```

Recommended interpreter:

```bash
python
```

## Expected Data Location

Example dataset layout:

```text
apor/data/
└── 007_gemma-27b_placements_25_10_reduced40_unplaced/
    ├── room_0000.json
    ├── room_0001.json
    ├── frequency_0000.json
    └── ...
```

If you are using another dataset, replace the dataset path in the commands below.

## Recommended End-to-End Command

This is the simplest end-to-end command to run PEM through the full APOR pipeline:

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

This command is suitable as a reference example. It will work as long as:

- the dataset path is correct
- the environment contains the required Python packages
- the requested profiles exist in the dataset

## What Gets Produced

The command above writes outputs under:

```text
results/
├── filtered/
└── PEM/
    ├── preprocessed/
    ├── predictions/
    └── metrics/
```

More specifically:

- `results/filtered/` contains the filtered raw scenes
- `results/PEM/preprocessed/` contains the PEM-ready scenarios
- `results/PEM/predictions/` contains the model outputs
- `results/PEM/metrics/` contains evaluation files

## Step-by-Step Version

If you want to run each stage manually, use:

```bash
python preprocess/make_filtered_dataset.py \
  --raw ./data/007_gemma-27b_placements_25_10_reduced40_unplaced \
  --out ./results/filtered_room_frequency \
  --profiles Room Frequency \
  --num_arr 6 \
  --seed 42 \
  --shard_by none \
  --write_pickle
```

```bash
python preprocess/preprocess_PEM.py \
  --dataset ./results/filtered_room_frequency/filtered_scenes.pkl \
  --out ./results/PEM/preprocessed/007_gemma-27b_placements_25_10_reduced40_unplaced_room_frequency \
  --seed 42 \
  --no-with_errs
```

```bash
python models/PEM/run_PEM.py \
  --dataset ./results/PEM/preprocessed/007_gemma-27b_placements_25_10_reduced40_unplaced_room_frequency/scenarios.pkl \
  --out ./results/PEM/predictions/007_gemma-27b_placements_25_10_reduced40_unplaced_room_frequency \
  --seed 42 \
  --max_scenarios 0 \
  --log_confidence
```

```bash
python evaluation/eval_PEM.py \
  --results ./results/PEM/predictions/007_gemma-27b_placements_25_10_reduced40_unplaced_room_frequency \
  --out ./results/PEM/metrics/007_gemma-27b_placements_25_10_reduced40_unplaced_room_frequency
```

## Notes

- `--max_scenarios 0` means no cap.
- `--no-with_errs` keeps only the non-error partial variants in preprocessing.
- the `pipeline.py` version is the easiest one to remember
- the step-by-step version is better for debugging

## Related Files

PEM currently relies on:

- `preprocess/preprocess_PEM.py`
- `models/PEM/run_PEM.py`
- `evaluation/eval_PEM.py`

Back to:

- [APOR README](../README.md)
- [APOR docs index](./README.md)
