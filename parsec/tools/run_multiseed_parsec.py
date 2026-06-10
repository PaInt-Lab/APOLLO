#!/usr/bin/env python3
"""Run PARSEC PEM/APOLLO over several local seeds with fixed CSLM predictions."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import pickle as pkl
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, List, Sequence


DEFAULT_SEEDS = [42, 43, 44, 45, 46]
DEFAULT_TAU = 0.15
DEFAULT_CSLM_DIR = "contextsortlm"
DEFAULT_OUT_DIR = "multiseed_pem_apollo_parsec"


def _default_parsec_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_python() -> str:
    for env_var in ("CONDA_PREFIX", "VIRTUAL_ENV"):
        env_root = os.environ.get(env_var)
        if env_root:
            candidate = Path(env_root) / "bin" / "python"
            if candidate.exists():
                return str(candidate)
    return sys.executable


def _run(cmd: Sequence[str], *, cwd: Path, dry_run: bool) -> None:
    print("$", " ".join(cmd))
    if not dry_run:
        subprocess.run(list(cmd), cwd=str(cwd), check=True)


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _has_pkls(path: Path) -> bool:
    return path.exists() and any(path.glob("*.pkl"))


def _inject_confidence(evaluated_root: Path, responses_root: Path) -> None:
    for pred_path in evaluated_root.glob("fold_*/predictions.pkl"):
        with pred_path.open("rb") as f:
            predictions = pkl.load(f)
        if not isinstance(predictions, dict):
            continue

        changed = False
        for scene_id, pred in predictions.items():
            if not isinstance(pred, dict):
                continue
            if isinstance(pred.get("confidence"), dict):
                continue
            response_path = responses_root / f"{scene_id}.pkl"
            if not response_path.exists():
                continue
            with response_path.open("rb") as f:
                response = pkl.load(f)
            if not isinstance(response, dict):
                continue
            confidence = response.get("confidence")
            if isinstance(confidence, dict):
                pred["confidence"] = confidence
                changed = True
            for key, value in response.items():
                if isinstance(key, str) and key.startswith("conf_"):
                    pred[key] = value
                    changed = True

        if changed:
            with pred_path.open("wb") as f:
                pkl.dump(predictions, f, protocol=pkl.HIGHEST_PROTOCOL)


def _load_parsec_sweep(parsec_root: Path):
    path = parsec_root / "tools" / "sweep_router_tau_parsec.py"
    spec = importlib.util.spec_from_file_location("parsec_sweep_router_tau", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ci_summary(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    keys = [
        "pa_macro",
        "pa_micro",
        "sed_mean",
        "igo_mean",
        "ipc_mean",
        "exact_success_rate",
        "scene_llm_call_rate",
        "object_llm_call_rate",
    ]
    out: List[Dict[str, Any]] = []
    methods = sorted({str(row.get("method")) for row in rows})
    for method in methods:
        method_rows = [row for row in rows if row.get("method") == method]
        for key in keys:
            values = [
                float(row[key])
                for row in method_rows
                if isinstance(row.get(key), (int, float))
            ]
            if not values:
                continue
            sd = stdev(values) if len(values) > 1 else 0.0
            ci95 = 2.776 * sd / math.sqrt(len(values)) if len(values) > 1 else 0.0
            out.append(
                {
                    "method": method,
                    "metric": key,
                    "n_seeds": len(values),
                    "mean": mean(values),
                    "std": sd,
                    "ci95_half_width": ci95,
                    "ci95_low": mean(values) - ci95,
                    "ci95_high": mean(values) + ci95,
                }
            )
    return out


def main() -> None:
    default_parsec_root = _default_parsec_root()
    default_results_root = default_parsec_root / "results" / "unseen_env"

    parser = argparse.ArgumentParser()
    parser.add_argument("--parsec_root", type=Path, default=default_parsec_root)
    parser.add_argument(
        "--model_b_pred",
        type=Path,
        default=default_results_root / DEFAULT_CSLM_DIR,
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=default_parsec_root / "data" / "eval_data" / "unseen_env",
    )
    parser.add_argument(
        "--fold",
        type=Path,
        default=default_parsec_root / "data" / "split_data" / "unseen_env.pkl",
    )
    parser.add_argument(
        "--out_root",
        type=Path,
        default=default_results_root / DEFAULT_OUT_DIR,
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--tau", type=float, default=DEFAULT_TAU)
    parser.add_argument("--unplaced_prob_threshold", type=float, default=0.80)
    parser.add_argument("--max_objects_to_route", type=int, default=0)
    parser.add_argument("--python", default=_default_python())
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    runner = args.parsec_root / "run_paintMLP_pairwisescoring_globalcontext_v4.py"
    router = args.parsec_root / "tools" / "useronly_router_object.py"
    for path in (runner, router, args.model_b_pred, args.dataset, args.fold):
        if not path.exists():
            raise FileNotFoundError(path)

    if str(args.parsec_root) not in sys.path:
        sys.path.insert(0, str(args.parsec_root))

    sweep = _load_parsec_sweep(args.parsec_root)

    seed_rows: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []

    print("PARSEC root:", args.parsec_root)
    print("Seeds:", ", ".join(str(seed) for seed in args.seeds))
    print("Tau:", args.tau)
    print("Output:", args.out_root)

    for seed in args.seeds:
        seed_root = args.out_root / f"seed_{seed}"
        pem_responses = seed_root / "pem" / "responses"
        pem_evaluated = seed_root / "pem" / "evaluated"
        apollo_responses = seed_root / "apollo" / "responses"
        apollo_evaluated = seed_root / "apollo" / "evaluated"

        if args.force or not (pem_responses / "runtime_summary.json").exists():
            pem_responses.mkdir(parents=True, exist_ok=True)
            _run(
                [
                    args.python,
                    str(runner),
                    f"--fold={args.fold}",
                    f"--dataset={args.dataset}",
                    f"--destination_folder={pem_responses}",
                    "--log_confidence",
                    f"--seed={seed}",
                ],
                cwd=args.parsec_root,
                dry_run=args.dry_run,
            )
        else:
            print(f"Skipping PEM, exists: {pem_responses}")

        if args.force or not (pem_evaluated / "fold_1" / "results.csv").exists():
            print(f"Evaluating PEM seed {seed}")
            if not args.dry_run:
                sweep.evaluate_responses(
                    parsec_root=args.parsec_root,
                    dataset=args.dataset,
                    fold=args.fold,
                    responses=pem_responses,
                    out=pem_evaluated,
                    allow_missing_responses=False,
                )
        else:
            print(f"Skipping PEM eval, exists: {pem_evaluated}")

        if not args.dry_run:
            _inject_confidence(pem_evaluated, pem_responses)

        if args.force or not _has_pkls(apollo_responses):
            apollo_responses.mkdir(parents=True, exist_ok=True)
            _run(
                [
                    args.python,
                    str(router),
                    "--model_a_pred",
                    str(pem_evaluated),
                    "--model_b_pred",
                    str(args.model_b_pred),
                    "--out",
                    str(apollo_responses),
                    "--parsec_repo",
                    str(args.parsec_root),
                    "--margin_threshold",
                    str(args.tau),
                    "--unplaced_prob_threshold",
                    str(args.unplaced_prob_threshold),
                    "--max_objects_to_route",
                    str(args.max_objects_to_route),
                ],
                cwd=args.parsec_root,
                dry_run=args.dry_run,
            )
        else:
            print(f"Skipping APOLLO router, exists: {apollo_responses}")

        if args.force or not (apollo_evaluated / "fold_1" / "results.csv").exists():
            print(f"Evaluating APOLLO seed {seed}")
            if not args.dry_run:
                sweep.evaluate_responses(
                    parsec_root=args.parsec_root,
                    dataset=args.dataset,
                    fold=args.fold,
                    responses=apollo_responses,
                    out=apollo_evaluated,
                    allow_missing_responses=False,
                )
        else:
            print(f"Skipping APOLLO eval, exists: {apollo_evaluated}")

        if args.dry_run:
            continue

        pem_summary = sweep.summarize_evaluated(pem_evaluated)
        apollo_summary = sweep.summarize_evaluated(apollo_evaluated)
        apollo_router = sweep.router_stats(apollo_responses)

        pem_overall = dict(pem_summary["overall"])
        pem_overall.update({"seed": seed, "method": "PEM"})
        apollo_overall = dict(apollo_summary["overall"])
        apollo_overall.update({"seed": seed, "method": "APOLLO"})
        apollo_overall.update(apollo_router)
        seed_rows.extend([pem_overall, apollo_overall])

        for row in pem_summary["by_fold"]:
            fold_row = dict(row)
            fold_row.update({"seed": seed, "method": "PEM"})
            fold_rows.append(fold_row)
        for row in apollo_summary["by_fold"]:
            fold_row = dict(row)
            fold_row.update({"seed": seed, "method": "APOLLO"})
            fold_rows.append(fold_row)

    if args.dry_run:
        return

    args.out_root.mkdir(parents=True, exist_ok=True)
    ci_rows = _ci_summary(seed_rows)
    _write_csv(args.out_root / "seed_summary.csv", seed_rows)
    _write_csv(args.out_root / "seed_by_fold.csv", fold_rows)
    _write_csv(args.out_root / "ci_summary.csv", ci_rows)
    (args.out_root / "seed_summary.json").write_text(
        json.dumps(seed_rows, indent=2), encoding="utf-8"
    )
    (args.out_root / "seed_by_fold.json").write_text(
        json.dumps(fold_rows, indent=2), encoding="utf-8"
    )
    (args.out_root / "ci_summary.json").write_text(
        json.dumps(ci_rows, indent=2), encoding="utf-8"
    )
    print(f"Wrote {args.out_root / 'ci_summary.csv'}")


if __name__ == "__main__":
    main()
