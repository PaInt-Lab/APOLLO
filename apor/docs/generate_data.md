# generate_data

This page documents the synthetic data generation workflow available in `apor/generate_data/`.

It is useful when you want to create new APOR-format user arrangement datasets from:

- the furniture catalog
- the object catalog
- the profile definitions
- an LLM used to generate placements

The main entrypoint is:

```text
generate_data/generate_dataset.py
```

## What It Produces

The generation pipeline writes one JSON file per synthetic user profile.

Typical output:

```text
data/<dataset_name>/
├── room_0000.json
├── room_0001.json
├── frequency_0000.json
└── ...
```

These files can then be used as input to the regular APOR benchmark pipeline.

## Required Local Files

The generator expects these catalog files to already be present under `data/`:

```text
data/
├── furnitures/furnitures.json
├── objects/objects.json
└── profiles/final_profiles.json
```

## LLM Backends

The generation code accepts different model identifiers through `LLM_MODEL`.

Common patterns include:

- `openai:gpt-4o`
- `hf:/path/to/local/model`
- an Ollama model name such as `gemma3:27b`

Use the format that matches your local setup.

## Recommended Command Pattern

The generation script is configured through environment variables.

Example:

```bash
cd /path/to/abstention-personalized-obj-rearrangement/apor

export LLM_MODEL="hf:/path/to/your/local/model"
export GENERATE_DATASET_OUTPUT_DIR="./data/007_example_generated_dataset"
export GENERATE_DATASET_PROFILE_TYPES="Room,Frequency"
export GENERATE_DATASET_NUM_USERS_PER_TYPE="3"
export GENERATE_DATASET_NUM_ENVS="5"
export GENERATE_DATASET_ARRANGEMENTS_PER_ENV="10"
export GENERATE_DATASET_ENVIRONMENT_TYPES="null"
export GENERATE_DATASET_OBJECT_POOL_SIZE="20"
export GENERATE_DATASET_OBJECT_POOL_MODE="mixed"

python generate_data/generate_dataset.py
```

This command will work once the paths and model identifier match your machine.

## Meaning of the Main Variables

| Variable | Meaning |
| --- | --- |
| `LLM_MODEL` | model used to generate placements |
| `GENERATE_DATASET_OUTPUT_DIR` | output dataset directory |
| `GENERATE_DATASET_PROFILE_TYPES` | profile types to generate |
| `GENERATE_DATASET_NUM_USERS_PER_TYPE` | number of users per profile |
| `GENERATE_DATASET_NUM_ENVS` | number of environments per user |
| `GENERATE_DATASET_ARRANGEMENTS_PER_ENV` | number of arrangements per environment |
| `GENERATE_DATASET_ENVIRONMENT_TYPES` | explicit environment list, or `null` for default rotation |
| `GENERATE_DATASET_OBJECT_POOL_SIZE` | number of objects sampled per arrangement |
| `GENERATE_DATASET_OBJECT_POOL_MODE` | object sampling mode, such as `mixed`, `room_only`, or `random` |

## Minimal Example

If you only want a very small debug dataset:

```bash
cd /path/to/abstention-personalized-obj-rearrangement/apor

export LLM_MODEL="hf:/path/to/your/local/model"
export GENERATE_DATASET_OUTPUT_DIR="./data/debug_generation"
export GENERATE_DATASET_PROFILE_TYPES="Room"
export GENERATE_DATASET_NUM_USERS_PER_TYPE="1"
export GENERATE_DATASET_NUM_ENVS="1"
export GENERATE_DATASET_ARRANGEMENTS_PER_ENV="2"
export GENERATE_DATASET_ENVIRONMENT_TYPES='["Kitchen"]'
export GENERATE_DATASET_OBJECT_POOL_SIZE="10"
export GENERATE_DATASET_OBJECT_POOL_MODE="mixed"

python generate_data/generate_dataset.py
```

## Validation

After generation, you can inspect completeness with:

```bash
python generate_data/check_arrangement_completeness.py \
  --data_dir ./data/debug_generation \
  --threshold 2
```

Adjust `--threshold` to match the number of valid arrangements you expect per environment.

## Using the Generated Data in APOR

Once the dataset has been generated, you can run the regular APOR pipeline on it.

Example:

```bash
python pipeline.py \
  --dataset ./data/007_example_generated_dataset \
  --profiles Room Frequency \
  --num_arr 6 \
  --models PEM \
  --steps filter preprocess run eval \
  --out ./results \
  --seed 42 \
  --no-with_errs
```

## Related Files

- `generate_data/generate_dataset.py`
- `generate_data/generate_user.py`
- `generate_data/arrangement_utils.py`
- `generate_data/environment_utils.py`
- `generate_data/check_arrangement_completeness.py`

Back to:

- [APOR README](../README.md)
- [APOR docs index](./README.md)
