"""Sweep APOLLO object-router thresholds over existing PEM and CSLM predictions.

This script does not rerun PEM or CSLM. It reuses fixed prediction folders,
combines them with ``useronly_router_object.py`` for several margin thresholds,
evaluates each hybrid prediction folder, and writes aggregate summaries.

Example:
    python apor/evaluation/sweep_router_tau.py \
        --model_a_root apor/results/surface_pairwisescoring_globalcontext_v4 \
        --model_b_root apor/results/contextsortlm_wfull_abstention \
        --out_root apor/results/router_tau_sweep_pem_cslm_fullabs_apor \
        --dataset_tag 007_gemma-27b_placements_25_10_reduced40_unplaced
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


DEFAULT_TAUS = [0.01, 0.05, 0.10, 0.15, 0.25]
DEFAULT_DATASET_TAG = "007_gemma-27b_placements_25_10_reduced40_unplaced"
DEFAULT_MODEL_A_DIR = "surface_pairwisescoring_globalcontext_v4"
DEFAULT_MODEL_B_DIR = "contextsortlm_wfull_abstention"
DEFAULT_OUT_DIR = "router_tau_sweep_pem_cslm_fullabs_apor"


def _default_python() -> str:
    """Prefer the active virtual/conda environment over system python."""
    for env_var in ("CONDA_PREFIX", "VIRTUAL_ENV"):
        env_root = os.environ.get(env_var)
        if not env_root:
            continue
        candidate = Path(env_root) / "bin" / "python"
        if candidate.exists():
            return str(candidate)
    return sys.executable


def _tau_label(tau: float) -> str:
    return f"tau_{tau:.2f}".replace(".", "p")


def _run(cmd: Sequence[str], *, cwd: Path, dry_run: bool) -> None:
    print("$", " ".join(cmd))
    if dry_run:
        return
    subprocess.run(list(cmd), cwd=str(cwd), check=True)


def _profile_groups(root: Path, dataset_tag: str) -> Dict[str, Path]:
    groups: Dict[str, Path] = {}
    if not root.exists():
        return groups

    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        pred_dir = child / "predictions" / dataset_tag
        if pred_dir.exists():
            groups[child.name] = pred_dir
    return groups


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_prediction_pkls(root: Path) -> Iterable[Path]:
    yield from root.rglob("*.pkl")


def _router_stats(prediction_root: Path) -> Dict[str, float]:
    n_scenes = 0
    scenes_routed = 0
    n_actionables = 0
    n_routed = 0

    for pkl_path in _iter_prediction_pkls(prediction_root):
        try:
            with pkl_path.open("rb") as f:
                rec = pickle.load(f)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        router = rec.get("router")
        if not isinstance(router, dict):
            continue

        scene_actionables = int(router.get("n_actionables") or 0)
        scene_routed = int(router.get("n_objects_routed_to_b") or 0)
        n_scenes += 1
        n_actionables += scene_actionables
        n_routed += scene_routed
        if scene_routed > 0:
            scenes_routed += 1

    return {
        "n_router_files": float(n_scenes),
        "scene_llm_call_rate": scenes_routed / n_scenes if n_scenes else 0.0,
        "object_llm_call_rate": n_routed / n_actionables if n_actionables else 0.0,
        "n_actionables": float(n_actionables),
        "n_objects_routed": float(n_routed),
    }


def _safe_float(value: Any) -> float | None:
    if isinstance(value, (float, int)):
        return float(value)
    return None


def _collect_group_summary(
    *,
    tau: float,
    group: str,
    prediction_root: Path,
    metrics_root: Path,
) -> Dict[str, Any]:
    summary_path = metrics_root / "summary.json"
    summary = _read_json(summary_path)
    overall = summary.get("overall", {})
    if not isinstance(overall, dict):
        overall = {}
    router = _router_stats(prediction_root)

    row: Dict[str, Any] = {
        "tau": tau,
        "profile_group": group,
        "prediction_root": str(prediction_root),
        "metrics_root": str(metrics_root),
    }
    for key in (
        "n_files",
        "pa",
        "pa_micro",
        "pa_macro",
        "pa_parsec_style",
        "pa_unplaced",
        "pa_unplaced_micro",
        "sed_mean",
        "igo_mean",
    ):
        row[key] = overall.get(key)
    row.update(router)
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
    if total_weight == 0:
        return None
    return total / total_weight


def _aggregate_tau(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    tau = rows[0]["tau"]
    n_files = sum(_safe_float(row.get("n_files")) or 0.0 for row in rows)
    n_router_files = sum(_safe_float(row.get("n_router_files")) or 0.0 for row in rows)
    n_actionables = sum(_safe_float(row.get("n_actionables")) or 0.0 for row in rows)
    n_objects_routed = sum(_safe_float(row.get("n_objects_routed")) or 0.0 for row in rows)

    return {
        "tau": tau,
        "n_profile_groups": len(rows),
        "n_files": n_files,
        "pa_micro_weighted": _weighted_mean(rows, "pa_micro", "n_files"),
        "pa_macro_weighted": _weighted_mean(rows, "pa_macro", "n_files"),
        "pa_unplaced_micro_weighted": _weighted_mean(rows, "pa_unplaced_micro", "n_files"),
        "sed_mean_weighted": _weighted_mean(rows, "sed_mean", "n_files"),
        "igo_mean_weighted": _weighted_mean(rows, "igo_mean", "n_files"),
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


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    default_results_root = repo_root / "apor" / "results"

    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=Path, default=default_results_root)
    parser.add_argument(
        "--model_a_root",
        type=Path,
        default=default_results_root / DEFAULT_MODEL_A_DIR,
    )
    parser.add_argument(
        "--model_b_root",
        type=Path,
        default=default_results_root / DEFAULT_MODEL_B_DIR,
    )
    parser.add_argument(
        "--out_root",
        type=Path,
        default=default_results_root / DEFAULT_OUT_DIR,
    )
    parser.add_argument("--dataset_tag", default=DEFAULT_DATASET_TAG)
    parser.add_argument("--taus", nargs="+", type=float, default=DEFAULT_TAUS)
    parser.add_argument("--unplaced_prob_threshold", type=float, default=0.90)
    parser.add_argument("--max_objects_to_route", type=int, default=0)
    parser.add_argument("--python", default=_default_python())
    parser.add_argument(
        "--groups",
        nargs="+",
        default=None,
        help="Optional subset of profile groups to run, e.g. RoomFreq TaxoEffi.",
    )
    parser.add_argument("--force", action="store_true", help="Rerun existing outputs.")
    parser.add_argument("--dry_run", action="store_true", help="Print commands only.")
    args = parser.parse_args()

    router_script = repo_root / "apor" / "evaluation" / "useronly_router_object.py"
    eval_script = repo_root / "apor" / "evaluation" / "eval_contextsortlm.py"
    if not router_script.exists():
        raise FileNotFoundError(router_script)
    if not eval_script.exists():
        raise FileNotFoundError(eval_script)

    model_a_groups = _profile_groups(args.model_a_root, args.dataset_tag)
    model_b_groups = _profile_groups(args.model_b_root, args.dataset_tag)
    common_groups = sorted(set(model_a_groups) & set(model_b_groups))
    if args.groups:
        requested = set(args.groups)
        common_groups = [group for group in common_groups if group in requested]
    if not common_groups:
        raise RuntimeError("No common profile groups found for the requested dataset tag.")

    print("Profile groups:", ", ".join(common_groups))
    print("Thresholds:", ", ".join(f"{tau:g}" for tau in args.taus))
    print("Output root:", args.out_root)
    print("Python:", args.python)

    all_group_rows: List[Dict[str, Any]] = []
    all_tau_rows: List[Dict[str, Any]] = []

    for tau in args.taus:
        tau_rows: List[Dict[str, Any]] = []
        tau_dir = args.out_root / _tau_label(float(tau))

        for group in common_groups:
            pred_out = tau_dir / group / "predictions" / args.dataset_tag
            metrics_out = tau_dir / group / "metrics" / args.dataset_tag
            summary_path = metrics_out / "summary.json"

            if args.force or not pred_out.exists():
                if not args.dry_run:
                    pred_out.mkdir(parents=True, exist_ok=True)
                _run(
                    [
                        args.python,
                        str(router_script),
                        "--model_a_pred",
                        str(model_a_groups[group]),
                        "--model_b_pred",
                        str(model_b_groups[group]),
                        "--out",
                        str(pred_out),
                        "--margin_threshold",
                        str(tau),
                        "--unplaced_prob_threshold",
                        str(args.unplaced_prob_threshold),
                        "--max_objects_to_route",
                        str(args.max_objects_to_route),
                    ],
                    cwd=repo_root,
                    dry_run=args.dry_run,
                )
            else:
                print(f"Skipping router, exists: {pred_out}")

            if args.force or not summary_path.exists():
                if not args.dry_run:
                    metrics_out.mkdir(parents=True, exist_ok=True)
                _run(
                    [
                        args.python,
                        str(eval_script),
                        "--results",
                        str(pred_out),
                        "--out",
                        str(metrics_out),
                    ],
                    cwd=repo_root,
                    dry_run=args.dry_run,
                )
            else:
                print(f"Skipping eval, exists: {summary_path}")

            if not args.dry_run:
                row = _collect_group_summary(
                    tau=float(tau),
                    group=group,
                    prediction_root=pred_out,
                    metrics_root=metrics_out,
                )
                tau_rows.append(row)
                all_group_rows.append(row)

        if not args.dry_run:
            tau_summary = _aggregate_tau(tau_rows)
            all_tau_rows.append(tau_summary)

    if not args.dry_run:
        args.out_root.mkdir(parents=True, exist_ok=True)
        _write_csv(args.out_root / "tau_by_group.csv", all_group_rows)
        _write_csv(args.out_root / "tau_summary.csv", all_tau_rows)
        (args.out_root / "tau_by_group.json").write_text(
            json.dumps(all_group_rows, indent=2), encoding="utf-8"
        )
        (args.out_root / "tau_summary.json").write_text(
            json.dumps(all_tau_rows, indent=2), encoding="utf-8"
        )
        print(f"Wrote {args.out_root / 'tau_summary.csv'}")
        print(f"Wrote {args.out_root / 'tau_by_group.csv'}")


if __name__ == "__main__":
    main()
