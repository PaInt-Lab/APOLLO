#!/usr/bin/env python3
"""Sweep PARSEC object-router thresholds over fixed PEM and CSLM predictions.

This script does not rerun paintMLP/PEM or ContextSortLM. It reuses evaluated
prediction folders, runs tools/useronly_router_object.py for several margin
thresholds, recomputes PARSEC metrics for each threshold, and writes aggregate
CSV/JSON summaries.

Example:
    python tools/sweep_router_tau_parsec.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle as pkl
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


DEFAULT_TAUS = [0.01, 0.05, 0.10, 0.15, 0.25, 0.35, 0.45]


def _default_parsec_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_python() -> str:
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


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pkl.load(f)


def _write_pickle(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pkl.dump(obj, f, protocol=pkl.HIGHEST_PROTOCOL)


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


def _read_results_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _iter_response_pkls(root: Path) -> Iterable[Path]:
    yield from root.rglob("*.pkl")


def router_stats(response_root: Path) -> Dict[str, float]:
    n_scenes = 0
    scenes_routed = 0
    n_actionables = 0
    n_routed = 0

    for path in _iter_response_pkls(response_root):
        try:
            rec = _load_pickle(path)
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


def evaluate_responses(
    *,
    parsec_root: Path,
    dataset: Path,
    fold: Path,
    responses: Path,
    out: Path,
    allow_missing_responses: bool,
) -> None:
    sys.path.insert(0, str(parsec_root))
    from utils import utils_data  # type: ignore
    from utils import utils_eval  # type: ignore

    fold_dict = _load_pickle(fold)
    if not isinstance(fold_dict, dict):
        raise ValueError(f"Expected fold dictionary at {fold}")

    out.mkdir(parents=True, exist_ok=True)

    for fkey, fold_df_dict in fold_dict.items():
        if fkey == "metadata":
            continue
        result_rows: List[Dict[str, Any]] = []
        prediction_dict: Dict[str, Any] = {}

        test_df_filtered = fold_df_dict["test"]
        test_df_filtered = utils_data.return_fold_max_observations(
            test_df_filtered,
            test_df_filtered["user_id"].unique().tolist(),
            None,
            None,
        )
        scene_ids = set(test_df_filtered["scene_id"].tolist())

        test_path = dataset / fkey / "test.pickle"
        test_batches_all = _load_pickle(test_path)
        test_batches = {
            key: val for key, val in test_batches_all.items() if key in scene_ids
        }

        missing = 0
        for scene_id, scene_dict in test_batches.items():
            response_path = responses / f"{scene_id}.pkl"
            if not response_path.exists():
                if allow_missing_responses:
                    missing += 1
                    continue
                raise FileNotFoundError(response_path)

            response_dict = _load_pickle(response_path)
            predicted_scene = response_dict["predicted"]
            partial_scene = scene_dict["partial"]
            goal_scene = scene_dict["goal"]

            edit_distance, ipc, igo = utils_eval.compute_eval_metrics(
                predicted_scene, goal_scene
            )
            unplaced_object_names = [
                o.name for o in scene_dict["partial"][-1].objects_on_surface
            ]
            num_misplaced_object_classes = len(set(unplaced_object_names))

            result_rows.append(
                {
                    "scene_id": scene_id,
                    "container_type": scene_dict["container_type"],
                    "household": scene_dict["household"],
                    "num_demonstrations": scene_dict["num_demonstrations"],
                    "num_removed_demonstrations": sum(
                        int(x) for x in scene_dict["num_removed_demonstrations"]
                    ),
                    "num_misplaced_objects": len(unplaced_object_names),
                    "num_misplaced_object_classes": num_misplaced_object_classes,
                    "edit_distance": edit_distance,
                    "igo": igo,
                    "ipc": ipc,
                }
            )

            prediction_dict[scene_id] = {
                "user_id": scene_dict.get("user_id"),
                "goal_label": scene_dict.get("goal_label"),
                "container_type": scene_dict.get("container_type"),
                "household": scene_dict.get("household"),
                "num_demonstrations": scene_dict.get("num_demonstrations"),
                "demonstration_scenes": [
                    deepcopy(x) for x in scene_dict["observed_arrangement_list"]
                ],
                "partial_scene": partial_scene,
                "goal_scene": goal_scene,
                "predicted_scene": predicted_scene,
            }
            if isinstance(response_dict.get("router"), dict):
                prediction_dict[scene_id]["router"] = response_dict["router"]

        if missing:
            print(f"WARNING: missing {missing} responses in {fkey}")
        if not result_rows:
            print(f"WARNING: no evaluated scenes for {fkey}; skipping")
            continue

        fold_out = out / fkey
        fold_out.mkdir(parents=True, exist_ok=True)
        _write_csv(fold_out / "results.csv", result_rows)
        _write_pickle(fold_out / "predictions.pkl", prediction_dict)


def summarize_evaluated(evaluated_root: Path) -> Dict[str, Any]:
    fold_rows: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []

    for fold_dir in sorted(evaluated_root.glob("fold_*")):
        csv_path = fold_dir / "results.csv"
        if not csv_path.exists():
            continue
        rows = _read_results_csv(csv_path)
        all_rows.extend(rows)
        fold_rows.append(_summarize_rows(rows, fold=fold_dir.name))

    overall = _summarize_rows(all_rows, fold="overall")
    return {"overall": overall, "by_fold": fold_rows}


def _summarize_rows(rows: Sequence[Dict[str, Any]], *, fold: str) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"fold": fold, "n_scenes": 0}

    edit = [_float(row.get("edit_distance")) for row in rows]
    igo = [_float(row.get("igo")) for row in rows]
    ipc = [_float(row.get("ipc")) for row in rows]
    num_obj = [_float(row.get("num_misplaced_objects")) for row in rows]
    pa_by_scene = [
        1.0 - (e / m) for e, m in zip(edit, num_obj) if m > 0
    ]
    total_obj = sum(num_obj)
    total_edit = sum(edit)

    return {
        "fold": fold,
        "n_scenes": n,
        "sed_mean": sum(edit) / n,
        "igo_mean": sum(igo) / n,
        "ipc_mean": sum(ipc) / n,
        "pa_macro": sum(pa_by_scene) / len(pa_by_scene) if pa_by_scene else None,
        "pa_micro": 1.0 - (total_edit / total_obj) if total_obj else None,
        "exact_success_rate": sum(1 for e in edit if e == 0) / n,
        "total_misplaced_objects": total_obj,
        "total_edit_distance": total_edit,
    }


def main() -> None:
    default_parsec_root = _default_parsec_root()
    parser = argparse.ArgumentParser()
    parser.add_argument("--parsec_root", type=Path, default=default_parsec_root)
    parser.add_argument(
        "--model_a_pred",
        type=Path,
        default=default_parsec_root
        / "results"
        / "unseen_env"
        / "paintMLP-pairwisescoring_globalcontext_v4_conf_evaluated",
    )
    parser.add_argument(
        "--model_b_pred",
        type=Path,
        default=default_parsec_root / "results" / "unseen_env" / "contextsortlm",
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
        default=default_parsec_root
        / "results"
        / "unseen_env"
        / "router_tau_sweep_pem_cslm_parsec",
    )
    parser.add_argument("--taus", nargs="+", type=float, default=DEFAULT_TAUS)
    parser.add_argument("--unplaced_prob_threshold", type=float, default=0.80)
    parser.add_argument("--max_objects_to_route", type=int, default=0)
    parser.add_argument("--python", default=_default_python())
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--allow_missing_responses", action="store_true")
    args = parser.parse_args()

    router_script = args.parsec_root / "tools" / "useronly_router_object.py"
    if not router_script.exists():
        raise FileNotFoundError(router_script)

    print("PARSEC root:", args.parsec_root)
    print("Model A:", args.model_a_pred)
    print("Model B:", args.model_b_pred)
    print("Dataset:", args.dataset)
    print("Fold:", args.fold)
    print("Thresholds:", ", ".join(f"{tau:g}" for tau in args.taus))
    print("Output root:", args.out_root)
    print("Python:", args.python)

    tau_summary_rows: List[Dict[str, Any]] = []
    fold_summary_rows: List[Dict[str, Any]] = []

    for tau in args.taus:
        tau_dir = args.out_root / _tau_label(float(tau))
        responses_dir = tau_dir / "responses"
        evaluated_dir = tau_dir / "evaluated"

        if args.force or not responses_dir.exists():
            if not args.dry_run:
                responses_dir.mkdir(parents=True, exist_ok=True)
            _run(
                [
                    args.python,
                    str(router_script),
                    "--model_a_pred",
                    str(args.model_a_pred),
                    "--model_b_pred",
                    str(args.model_b_pred),
                    "--out",
                    str(responses_dir),
                    "--parsec_repo",
                    str(args.parsec_root),
                    "--margin_threshold",
                    str(tau),
                    "--unplaced_prob_threshold",
                    str(args.unplaced_prob_threshold),
                    "--max_objects_to_route",
                    str(args.max_objects_to_route),
                ],
                cwd=args.parsec_root,
                dry_run=args.dry_run,
            )
        else:
            print(f"Skipping router, exists: {responses_dir}")

        if args.force or not (evaluated_dir / "fold_1" / "results.csv").exists():
            print(f"Evaluating {responses_dir} -> {evaluated_dir}")
            if not args.dry_run:
                evaluate_responses(
                    parsec_root=args.parsec_root,
                    dataset=args.dataset,
                    fold=args.fold,
                    responses=responses_dir,
                    out=evaluated_dir,
                    allow_missing_responses=args.allow_missing_responses,
                )
        else:
            print(f"Skipping eval, exists: {evaluated_dir}")

        if args.dry_run:
            continue

        eval_summary = summarize_evaluated(evaluated_dir)
        router = router_stats(responses_dir)
        overall = dict(eval_summary["overall"])
        overall["tau"] = float(tau)
        overall.update(router)
        tau_summary_rows.append(overall)

        for row in eval_summary["by_fold"]:
            fold_row = dict(row)
            fold_row["tau"] = float(tau)
            fold_summary_rows.append(fold_row)

        (tau_dir / "summary.json").write_text(
            json.dumps({"eval": eval_summary, "router": router}, indent=2),
            encoding="utf-8",
        )

    if not args.dry_run:
        args.out_root.mkdir(parents=True, exist_ok=True)
        _write_csv(args.out_root / "tau_summary.csv", tau_summary_rows)
        _write_csv(args.out_root / "tau_by_fold.csv", fold_summary_rows)
        (args.out_root / "tau_summary.json").write_text(
            json.dumps(tau_summary_rows, indent=2), encoding="utf-8"
        )
        (args.out_root / "tau_by_fold.json").write_text(
            json.dumps(fold_summary_rows, indent=2), encoding="utf-8"
        )
        print(f"Wrote {args.out_root / 'tau_summary.csv'}")
        print(f"Wrote {args.out_root / 'tau_by_fold.csv'}")


if __name__ == "__main__":
    main()
