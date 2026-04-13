"""
Master pipeline script for evaluation of arrangement models.

This script decides:
1. Which profiles and number of arrangements to include.
2. Which models to run.
3. Whether to run preprocess, inference, evaluation, or result combination.

Usage:
    python pipeline.py \
        --dataset ./data/006_gpt-4o_placements_09_09 \
        --profiles Room Frequency \
        --num_arr 6 \
        --models contextsortlm \
        --steps filter preprocess \
        --out ./results \
        --seed 42 \
        --with_errs
"""

import argparse
from pathlib import Path
import subprocess
import sys


def main(args):
    dataset_path = Path(args.dataset)
    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)

    # --------------------------
    # Step 1. Dataset filtering
    # --------------------------
    print(f"Using dataset at {dataset_path}")
    print(f"Profiles selected: {args.profiles}")
    print(f"Number of arrangements per user: {args.num_arr}")

    # 1) Building the filtered dataset
    if "filter" in args.steps:
        subprocess.run(
            [
                sys.executable,
                "preprocess/make_filtered_dataset.py",
                "--raw",
                str(Path(args.dataset)),
                "--out",
                str(out_path / "filtered"),
                "--profiles",
                *args.profiles,  # si vide => pas de filtre
                "--num_arr",
                str(args.num_arr),
                "--seed",
                str(args.seed),
                "--shard_by",
                "none",
                "--write_pickle",
            ]
        )

        filtered_root = out_path / "filtered"
        filtered_jsonl = filtered_root / "filtered_scenes.jsonl"
        filtered_pkl = filtered_root / "filtered_scenes.pkl"

    # --------------------------
    # Step 2. Loop over models
    # --------------------------
    for model in args.models:
        print(f"\nProcessing model: {model}")

        # Pass the data name for sorting the results
        data_tag = (
            dataset_path.name  # if dataset_path.is_dir() else dataset_path.parent.name
        )
        pred_out_dir = out_path / model / "predictions" / data_tag
        metrics_out_dir = out_path / model / "metrics" / data_tag

        if "preprocess" in args.steps:
            print(f"   Preprocessing for {model}")
            # Choose script, with fallback to base contextsortlm if var-specific missing bc not needed
            preprocess_script = Path(f"preprocess/preprocess_{model}.py")
            if not preprocess_script.exists() and model.startswith("contextsortlm"):
                preprocess_script = Path("preprocess/preprocess_contextsortlm.py")

            cmd = [
                sys.executable,
                str(preprocess_script),
                "--dataset",
                str(filtered_pkl),
                "--out",
                str(out_path / model / "preprocessed"),
                "--seed",
                str(args.seed),
            ]
            if model == "contextsortlm" or "tidybot" or "surface_rf":
                cmd.append("--with_errs" if args.with_errs else "--no-with_errs")
            subprocess.run(cmd)

        if "run" in args.steps:
            print(f"   Running inference for {model}")

            pred_out_dir.mkdir(parents=True, exist_ok=True)
            print(pred_out_dir)
            metrics_out_dir.mkdir(parents=True, exist_ok=True)

            subprocess.run(
                [
                    sys.executable,
                    f"models/{model}/run_{model}.py",
                    "--dataset",
                    str(out_path / model / "preprocessed" / "scenarios.pkl"),
                    "--out",
                    str(pred_out_dir),
                    "--max_scenarios",
                    str(0),
                    "--log_confidence",
                ]
            )

        if "eval" in args.steps:
            print(f"   Evaluating results for {model}")
            # safety: avoid evaluating if there are no predictions
            if not pred_out_dir.exists():
                print(f"   ⚠️ Predictions not found at {pred_out_dir}. Skipping.")
                continue
            metrics_out_dir.mkdir(parents=True, exist_ok=True)
            # Choose script, with fallback to base contextsortlm if var-specific missing bc not needed
            eval_script = Path(f"evaluation/eval_{model}.py")
            if not eval_script.exists() and model.startswith("contextsortlm"):
                eval_script = Path("evaluation/eval_contextsortlm.py")

            subprocess.run(
                [
                    sys.executable,
                    str(eval_script),
                    "--results",
                    str(pred_out_dir),
                    # "results/contextsortlm/predictions/no_err_006_gpt-4o_placements_09_09/",
                    "--out",
                    str(metrics_out_dir),
                ]
            )

        if "visualize" in args.steps:
            print(f"   Visualizing results for {model}")
            # safety: avoid evaluating if there are no predictions
            if not metrics_out_dir.exists():
                print(f"   ⚠️ Metrics not found at {metrics_out_dir}. Skipping.")
                continue
            viz_out_dir = metrics_out_dir / "viz"
            viz_out_dir.mkdir(parents=True, exist_ok=True)
            # Choose script, with fallback to base contextsortlm if var-specific missing bc not needed
            visualize_script = Path(f"visualize/visualize_{model}.py")
            if not visualize_script.exists() and model.startswith("contextsortlm"):
                visualize_script = Path("visualize/visualize_contextsortlm.py")

            subprocess.run(
                [
                    sys.executable,
                    str(visualize_script),
                    "--metrics",
                    str(metrics_out_dir),
                    # "results/contextsortlm/predictions/no_err_006_gpt-4o_placements_09_09/",
                    "--out",
                    str(viz_out_dir),
                ]
            )

    # --------------------------
    # Step 3. Combination / Visualization
    # --------------------------
    if "combine" in args.steps:
        print("Combining and visualizing results...")
        subprocess.run(
            [
                sys.executable,
                "combine_results.py",
                "--models",
                *args.models,
                "--root",
                str(out_path),
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset", type=str, required=True, help="Path to raw dataset (JSON folders)"
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=[],
        help="List of profile types to keep (e.g., Visual Bee Zonal)",
    )
    parser.add_argument(
        "--num_arr",
        type=int,
        default=6,
        help="Exact number of arrangements per env per user (envs with fewer are skipped).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["contextsortlm"],
        help="Models to include in pipeline",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["filter", "preprocess", "run", "eval", "combine"],
        help="Which steps to run (filter, preprocess, run, eval, combine)",
    )
    parser.add_argument(
        "--out", type=str, required=True, help="Output folder for all results"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--with_errs",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include partial-error scenarios during preprocessing (use --no-with_errs to drop them where supported)",
    )

    args = parser.parse_args()
    main(args)
