#!/usr/bin/env python3
"""Run APOR PEM/APOLLO over several local seeds with fixed CSLM predictions."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, Iterable, List, Sequence


DEFAULT_DATASET_TAG = "007_gemma-27b_placements_25_10_reduced40_unplaced"
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
DEFAULT_TAU = 0.05
DEFAULT_PEM_DIR = "surface_pairwisescoring_globalcontext_v4"
DEFAULT_CSLM_DIR = "contextsortlm_wfull_abstention"
DEFAULT_OUT_DIR = "multiseed_pem_apollo_apor"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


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


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _profile_groups(preprocessed_root: Path) -> List[str]:
    groups: List[str] = []
    for child in sorted(preprocessed_root.iterdir()):
        if (child / "preprocessed" / "scenarios.pkl").exists():
            groups.append(child.name)
    return groups


def _count_pkls(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(1 for _ in root.rglob("*.pkl"))


def _safe_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _metric_row(
    *,
    seed: int,
    method: str,
    group: str,
    metrics_root: Path,
    router_stats: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    summary = _read_json(metrics_root / "summary.json")
    overall = summary.get("overall", {})
    row: Dict[str, Any] = {
        "seed": seed,
        "method": method,
        "profile_group": group,
        "metrics_root": str(metrics_root),
    }
    for key in (
        "n_files",
        "pa_micro",
        "pa_macro",
        "pa_unplaced_micro",
        "sed_mean",
        "igo_mean",
    ):
        row[key] = overall.get(key)
    if router_stats:
        row.update(router_stats)
    return row


def _weighted_mean(rows: Sequence[Dict[str, Any]], key: str, weight_key: str) -> float | None:
    total_weight = 0.0
    total = 0.0
    for row in rows:
        value = _safe_float(row.get(key))
        weight = _safe_float(row.get(weight_key))
        if value is None or weight is None:
            continue
        total += value * weight
        total_weight += weight
    return total / total_weight if total_weight else None


def _aggregate_seed(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    seed = int(rows[0]["seed"])
    method = str(rows[0]["method"])
    n_files = sum(_safe_float(row.get("n_files")) or 0.0 for row in rows)
    n_router_files = sum(_safe_float(row.get("n_router_files")) or 0.0 for row in rows)
    n_actionables = sum(_safe_float(row.get("n_actionables")) or 0.0 for row in rows)
    n_objects_routed = sum(_safe_float(row.get("n_objects_routed")) or 0.0 for row in rows)
    out = {
        "seed": seed,
        "method": method,
        "n_profile_groups": len(rows),
        "n_files": n_files,
        "pa_micro_weighted": _weighted_mean(rows, "pa_micro", "n_files"),
        "pa_macro_weighted": _weighted_mean(rows, "pa_macro", "n_files"),
        "pa_unplaced_micro_weighted": _weighted_mean(rows, "pa_unplaced_micro", "n_files"),
        "sed_mean_weighted": _weighted_mean(rows, "sed_mean", "n_files"),
        "igo_mean_weighted": _weighted_mean(rows, "igo_mean", "n_files"),
    }
    if n_router_files:
        out.update(
            {
                "scene_llm_call_rate": _weighted_mean(
                    rows, "scene_llm_call_rate", "n_router_files"
                ),
                "object_llm_call_rate": (
                    n_objects_routed / n_actionables if n_actionables else 0.0
                ),
                "n_router_files": n_router_files,
                "n_actionables": n_actionables,
                "n_objects_routed": n_objects_routed,
            }
        )
    return out


def _ci_summary(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    keys = [
        "pa_micro_weighted",
        "pa_macro_weighted",
        "pa_unplaced_micro_weighted",
        "sed_mean_weighted",
        "igo_mean_weighted",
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


def _router_stats_fn():
    root = _repo_root()
    sys.path.insert(0, str(root))
    from apor.evaluation.sweep_router_tau import _router_stats

    return _router_stats


def main() -> None:
    repo_root = _repo_root()
    default_results_root = repo_root / "apor" / "results"
    default_pem_root = default_results_root / DEFAULT_PEM_DIR
    default_cslm_root = default_results_root / DEFAULT_CSLM_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=Path, default=default_results_root)
    parser.add_argument("--pem_base_root", type=Path, default=default_pem_root)
    parser.add_argument("--cslm_root", type=Path, default=default_cslm_root)
    parser.add_argument(
        "--scenario_root",
        type=Path,
        default=default_cslm_root,
        help=(
            "Root containing the final preprocessed scenarios.pkl per profile group. "
            "Defaults to the fixed CSLM outputs so PEM/APOLLO use the same eval cases."
        ),
    )
    parser.add_argument(
        "--pem_metadata_root",
        type=Path,
        default=default_pem_root,
        help="Root containing PEM object_vocab.json and env_surfaces.json per group.",
    )
    parser.add_argument(
        "--out_root",
        type=Path,
        default=default_results_root / DEFAULT_OUT_DIR,
    )
    parser.add_argument("--dataset_tag", default=DEFAULT_DATASET_TAG)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--tau", type=float, default=DEFAULT_TAU)
    parser.add_argument("--unplaced_prob_threshold", type=float, default=0.90)
    parser.add_argument("--max_objects_to_route", type=int, default=0)
    parser.add_argument("--python", default=_default_python())
    parser.add_argument("--groups", nargs="+", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    run_pem = repo_root / "apor" / "models" / "PEM" / "run_PEM.py"
    eval_pem = repo_root / "apor" / "evaluation" / "eval_PEM.py"
    router = repo_root / "apor" / "evaluation" / "useronly_router_object.py"
    eval_context = repo_root / "apor" / "evaluation" / "eval_contextsortlm.py"

    for path in (run_pem, eval_pem, router, eval_context):
        if not path.exists():
            raise FileNotFoundError(path)

    groups = _profile_groups(args.scenario_root)
    if args.groups:
        requested = set(args.groups)
        groups = [group for group in groups if group in requested]
    if not groups:
        raise RuntimeError("No APOR groups found.")

    router_stats = _router_stats_fn()
    group_rows: List[Dict[str, Any]] = []
    seed_rows: List[Dict[str, Any]] = []

    print("Groups:", ", ".join(groups))
    print("Seeds:", ", ".join(str(seed) for seed in args.seeds))
    print("Tau:", args.tau)
    print("Output:", args.out_root)

    for seed in args.seeds:
        pem_seed_rows: List[Dict[str, Any]] = []
        apollo_seed_rows: List[Dict[str, Any]] = []
        seed_root = args.out_root / f"seed_{seed}"

        for group in groups:
            preprocessed = args.scenario_root / group / "preprocessed" / "scenarios.pkl"
            vocab_path = (
                args.pem_metadata_root / group / "preprocessed" / "object_vocab.json"
            )
            surfaces_path = (
                args.pem_metadata_root / group / "preprocessed" / "env_surfaces.json"
            )
            cslm_pred = args.cslm_root / group / "predictions" / args.dataset_tag
            if not preprocessed.exists():
                raise FileNotFoundError(preprocessed)
            if not vocab_path.exists():
                raise FileNotFoundError(vocab_path)
            if not surfaces_path.exists():
                raise FileNotFoundError(surfaces_path)
            if not cslm_pred.exists():
                raise FileNotFoundError(cslm_pred)
            expected_n = _count_pkls(cslm_pred)

            pem_pred = seed_root / "pem" / group / "predictions" / args.dataset_tag
            pem_metrics = seed_root / "pem" / group / "metrics" / args.dataset_tag
            apollo_pred = seed_root / "apollo" / group / "predictions" / args.dataset_tag
            apollo_metrics = seed_root / "apollo" / group / "metrics" / args.dataset_tag

            if args.force or not (pem_pred / "runtime_summary.json").exists():
                pem_pred.mkdir(parents=True, exist_ok=True)
                _run(
                    [
                        args.python,
                        str(run_pem),
                        "--dataset",
                        str(preprocessed),
                        "--out",
                        str(pem_pred),
                        "--max_scenarios",
                        "0",
                        "--seed",
                        str(seed),
                        "--vocab",
                        str(vocab_path),
                        "--surfaces",
                        str(surfaces_path),
                        "--log_confidence",
                    ],
                    cwd=repo_root,
                    dry_run=args.dry_run,
                )
            else:
                print(f"Skipping PEM, exists: {pem_pred}")

            if args.force or not (pem_metrics / "summary.json").exists():
                pem_metrics.mkdir(parents=True, exist_ok=True)
                _run(
                    [
                        args.python,
                        str(eval_pem),
                        "--results",
                        str(pem_pred),
                        "--out",
                        str(pem_metrics),
                    ],
                    cwd=repo_root,
                    dry_run=args.dry_run,
                )
            else:
                print(f"Skipping PEM eval, exists: {pem_metrics}")

            if args.force or _count_pkls(apollo_pred) != expected_n:
                apollo_pred.mkdir(parents=True, exist_ok=True)
                _run(
                    [
                        args.python,
                        str(router),
                        "--model_a_pred",
                        str(pem_pred),
                        "--model_b_pred",
                        str(cslm_pred),
                        "--out",
                        str(apollo_pred),
                        "--margin_threshold",
                        str(args.tau),
                        "--unplaced_prob_threshold",
                        str(args.unplaced_prob_threshold),
                        "--max_objects_to_route",
                        str(args.max_objects_to_route),
                    ],
                    cwd=repo_root,
                    dry_run=args.dry_run,
                )
            else:
                print(f"Skipping APOLLO router, exists: {apollo_pred}")

            if args.force or not (apollo_metrics / "summary.json").exists():
                apollo_metrics.mkdir(parents=True, exist_ok=True)
                _run(
                    [
                        args.python,
                        str(eval_context),
                        "--results",
                        str(apollo_pred),
                        "--out",
                        str(apollo_metrics),
                    ],
                    cwd=repo_root,
                    dry_run=args.dry_run,
                )
            else:
                print(f"Skipping APOLLO eval, exists: {apollo_metrics}")

            if args.dry_run:
                continue

            pem_row = _metric_row(
                seed=seed, method="PEM", group=group, metrics_root=pem_metrics
            )
            apollo_row = _metric_row(
                seed=seed,
                method="APOLLO",
                group=group,
                metrics_root=apollo_metrics,
                router_stats=router_stats(apollo_pred),
            )
            group_rows.extend([pem_row, apollo_row])
            pem_seed_rows.append(pem_row)
            apollo_seed_rows.append(apollo_row)

        if not args.dry_run:
            seed_rows.append(_aggregate_seed(pem_seed_rows))
            seed_rows.append(_aggregate_seed(apollo_seed_rows))

    if args.dry_run:
        return

    args.out_root.mkdir(parents=True, exist_ok=True)
    ci_rows = _ci_summary(seed_rows)
    _write_csv(args.out_root / "seed_by_group.csv", group_rows)
    _write_csv(args.out_root / "seed_summary.csv", seed_rows)
    _write_csv(args.out_root / "ci_summary.csv", ci_rows)
    (args.out_root / "seed_by_group.json").write_text(
        json.dumps(group_rows, indent=2), encoding="utf-8"
    )
    (args.out_root / "seed_summary.json").write_text(
        json.dumps(seed_rows, indent=2), encoding="utf-8"
    )
    (args.out_root / "ci_summary.json").write_text(
        json.dumps(ci_rows, indent=2), encoding="utf-8"
    )
    print(f"Wrote {args.out_root / 'ci_summary.csv'}")


if __name__ == "__main__":
    main()
