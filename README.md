# Abstention Personalized Object Rearrangement

This repository gathers the code and documentation used to study **personalized object rearrangement**, including the ability for a model to **abstain** and leave objects unplaced when that is the correct behavior for a given user.

The project is organized around two complementary codebases:

- **APOR**: our benchmark and model implementations, including the personalized models used in the paper.
- **PARSEC**: a curated space for the external PARSEC-based code and experiments used for comparison and interoperability.

The associated paper studies how to predict object placements from a user's previous arrangements, with a focus on:

- personalized placement behavior
- partial-scene completion
- abstention / leaving objects unplaced when appropriate
- comparison between our APOR pipeline and PARSEC-style baselines

References:

- Paper: [link to paper]()
- Project page: [link to project page]()
- Dataset release: [link to dataset]()

## Repository Structure

```text
abstention-personalized-obj-rearrangement/
├── README.md
├── apor/
│   ├── README.md
│   ├── docs/
│   ├── data/
│   ├── models/
│   ├── preprocess/
│   ├── evaluation/
│   ├── visualize/
│   └── pipeline.py
└── parsec/
    └── README.md
```

## Subprojects

### APOR

`apor/` contains the benchmark and the personalized models we maintain directly in this repository.

Typical use cases:

- filter a dataset by profile
- preprocess scenarios for a model
- run a model
- evaluate predictions
- generate figures and tables
- generate synthetic arrangement datasets

Start here:

- [APOR README](./apor/README.md)
- [APOR docs](./apor/docs/README.md)

### PARSEC

`parsec/` is reserved for the PARSEC-side code and references. This part is intentionally kept separate from APOR so that the two pipelines can coexist cleanly without forcing a full internal merge.

References:

- Original PARSEC repository: [link to original PARSEC repo](https://github.com/kartikvrama/parsec/blob/main/README.md)
- Local PARSEC notes: [PARSEC README](./parsec/README.md)

## Current Documentation Scope

At this stage, the APOR documentation includes guides for:

- **PEM**
- **data generation**

Additional model and workflow docs will be added progressively for:

- ContextSortLM
- ContextSortLM with full abstention
- router-based workflows
- result aggregation and presentation
