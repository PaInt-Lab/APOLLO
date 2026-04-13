# eval_contextsortlm.py
import argparse
import csv
import json
import math
from pathlib import Path
import pickle as pkl
from typing import Dict, List, Tuple, Any, Optional, DefaultDict, Set
from collections import defaultdict
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# On réutilise tes helpers
from utils.utils_eval_custom import (
    compute_edit_distance_dict,
    compute_igo_dict,
    _find_unplaced_key,
)


def _safe_get(d: dict, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _mode_category(mode: str) -> str:
    if mode == "empty":
        return "empty"
    if "_err" in mode:
        return "partial_errors"
    if mode.endswith("_correct"):
        return "partial_correct"
    return "other"


def _pred_goal_maps(scene_dict: Dict[str, Any]) -> Dict[str, str]:
    """scene_dict['placements'] -> map objet->surface"""
    pl = scene_dict.get("placements", {}) if scene_dict else {}
    return {o: s for s, objs in pl.items() for o in (objs or [])}


def _pa_counts(predicted: Dict, goal: Dict, partial: Dict) -> Tuple[int, int]:
    """
    Retourne (n_correct, n_total) pour PA micro, restreint aux objets actionnables:
      actionable = objets dans partial[UNPLACED].
    Penalise aussi les objets que le modèle place alors qu'ils doivent rester UNPLACED
    (car goal_map[obj] == UNPLACED).
    """
    pred_map = _pred_goal_maps(predicted)
    goal_map = _pred_goal_maps(goal)

    p_unplaced_key = _find_unplaced_key(partial.get("placements", {}))
    actionable = list(
        _safe_get(partial, "placements", p_unplaced_key, default=[]) or []
    )

    n_total = len(actionable)
    n_correct = 0
    for o in actionable:
        if pred_map.get(o) == goal_map.get(o):
            n_correct += 1
    return n_correct, n_total


def _actionable_n(partial: Dict) -> int:
    pk = _find_unplaced_key(partial.get("placements", {}))
    return len(partial.get("placements", {}).get(pk, []) or [])


def _goal_removed_objects(goal: Dict, partial: Dict) -> Set[str]:
    """Return objects placed in GOAL but currently UNPLACED in PARTIAL."""
    g_pl = goal.get("placements", {}) if isinstance(goal, dict) else {}
    p_pl = partial.get("placements", {}) if isinstance(partial, dict) else {}

    g_unpl = _find_unplaced_key(g_pl)
    p_unpl = _find_unplaced_key(p_pl)

    # Objets placés quelque part dans le GOAL (sauf UNPLACED du goal)
    goal_placed_objs = {
        o for surf, objs in g_pl.items() if surf != g_unpl for o in (objs or [])
    }

    # Objets actuellement UNPLACED dans le PARTIAL
    partial_unplaced_objs = set(p_pl.get(p_unpl, []) or [])

    # Ceux à replacer au sens PARSEC : présents dans le goal (placés) et retirés dans le partial
    return goal_placed_objs & partial_unplaced_objs


def _true_unplaced_objects(goal: Dict, partial: Dict) -> Set[str]:
    """Objects that are UNPLACED in both GOAL and PARTIAL (should remain unplaced)."""
    g_pl = goal.get("placements", {}) if isinstance(goal, dict) else {}
    p_pl = partial.get("placements", {}) if isinstance(partial, dict) else {}

    g_unpl = _find_unplaced_key(g_pl)
    p_unpl = _find_unplaced_key(p_pl)

    goal_unplaced_objs = set(g_pl.get(g_unpl, []) or [])
    partial_unplaced_objs = set(p_pl.get(p_unpl, []) or [])
    return goal_unplaced_objs & partial_unplaced_objs


def _profile_of(rec: Dict, pkl_path: Path) -> str:
    return _safe_get(rec, "meta", "profile_type") or pkl_path.parent.name


def _csv_write(rows: List[Dict[str, Any]], out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        # Write an empty file with header for consistency
        header = [
            "scenario_id",
            "user_id",
            "env_id",
            "profile_type",
            "mode",
            "mode_category",
            "actionable_n",
            "sed",
            "sed_parsec",
            "igo",
            "pa",
            "pa_parsec_style",
            "pa_parsec_correct",
            "pa_parsec_total",
            "pa_correct",
            "pa_total",
            "gt_total_pairs",
            "file",
        ]
        with out_csv.open("w", newline="") as f:
            csv.writer(f).writerow(header)
        return
    header = list(rows[0].keys())
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def _agg_finalize_pa(correct: int, total: int) -> Optional[float]:
    return (correct / total) if total > 0 else None


def _summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Construit:
      - overall
      - by_profile
      - by_actionable_n (k)
      - by_mode_category (empty / partial_correct / partial_errors / other)
    Conventions:
      * SED/IGO: moyenne (macro) sur scénarios du groupe
      * PA (pa_mix): micro-agrégée (somme des correct / somme des total)
      * PA_parsec_style (pa_place): moyenne macro (moyenne simple des valeurs par scène)
      * NOTE: for consistent reporting, we also expose macro/micro variants of
        pa_mix, pa_place, and pa_unplaced in the aggregated summary.
    """
    overall = {
        "n_files": 0,
        "sed_mean": None,
        "igo_mean": None,
        "pa": None,
        "pa_micro": None,
        "pa_macro": None,
        "pa_parsec_style": None,
        "pa_parsec_micro": None,
        "pa_parsec_macro": None,
        "pa_unplaced": None,
        "pa_unplaced_micro": None,
        "pa_unplaced_macro": None,
        "unplaced_ratio": None,
        "pa_top2": None,
        "pa_top3": None,
        "pa_parsec_top2": None,
        "pa_parsec_top3": None,
    }
    by_profile: DefaultDict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "n_files": 0,
            "sed_sum": 0.0,
            "igo_sum": 0.0,
            "pa_correct": 0,
            "pa_total": 0,
            "sed_mean": None,
            "igo_mean": None,
            "pa": None,
            "pa_micro": None,
            "pa_macro": None,
            "pa_sum": 0.0,
            "pa_count": 0,
            "pa_parsec_sum": 0.0,
            "pa_parsec_count": 0,
            "pa_parsec_style": None,
            "pa_parsec_micro": None,
            "pa_parsec_macro": None,
            "pa_parsec_correct": 0,
            "pa_parsec_total": 0,
            "pa_unplaced_correct": 0,
            "pa_unplaced_total": 0,
            "pa_unplaced": None,
            "pa_unplaced_micro": None,
            "pa_unplaced_macro": None,
            "pa_unplaced_sum": 0.0,
            "pa_unplaced_count": 0,
            "pa_top2_correct": 0,
            "pa_top2_total": 0,
            "pa_top2": None,
            "pa_top3_correct": 0,
            "pa_top3_total": 0,
            "pa_top3": None,
            "pa_parsec_top2_sum": 0.0,
            "pa_parsec_top2_count": 0,
            "pa_parsec_top2": None,
            "pa_parsec_top3_sum": 0.0,
            "pa_parsec_top3_count": 0,
            "pa_parsec_top3": None,
            "actionable_hist": {},
        }
    )
    by_actionable: DefaultDict[int, Dict[str, Any]] = defaultdict(
        lambda: {
            "n_files": 0,
            "sed_sum": 0.0,
            "igo_sum": 0.0,
            "pa_correct": 0,
            "pa_total": 0,
            "sed_mean": None,
            "igo_mean": None,
            "pa": None,
            "pa_micro": None,
            "pa_macro": None,
            "pa_sum": 0.0,
            "pa_count": 0,
            "pa_parsec_sum": 0.0,
            "pa_parsec_count": 0,
            "pa_parsec_style": None,
            "pa_parsec_micro": None,
            "pa_parsec_macro": None,
            "pa_parsec_correct": 0,
            "pa_parsec_total": 0,
            "pa_unplaced_correct": 0,
            "pa_unplaced_total": 0,
            "pa_unplaced": None,
            "pa_unplaced_micro": None,
            "pa_unplaced_macro": None,
            "pa_unplaced_sum": 0.0,
            "pa_unplaced_count": 0,
            "pa_top2_correct": 0,
            "pa_top2_total": 0,
            "pa_top2": None,
            "pa_top3_correct": 0,
            "pa_top3_total": 0,
            "pa_top3": None,
            "pa_parsec_top2_sum": 0.0,
            "pa_parsec_top2_count": 0,
            "pa_parsec_top2": None,
            "pa_parsec_top3_sum": 0.0,
            "pa_parsec_top3_count": 0,
            "pa_parsec_top3": None,
        }
    )
    by_modecat: DefaultDict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "n_files": 0,
            "sed_sum": 0.0,
            "igo_sum": 0.0,
            "pa_correct": 0,
            "pa_total": 0,
            "sed_mean": None,
            "igo_mean": None,
            "pa": None,
            "pa_micro": None,
            "pa_macro": None,
            "pa_sum": 0.0,
            "pa_count": 0,
            "pa_parsec_sum": 0.0,
            "pa_parsec_count": 0,
            "pa_parsec_style": None,
            "pa_parsec_micro": None,
            "pa_parsec_macro": None,
            "pa_parsec_correct": 0,
            "pa_parsec_total": 0,
            "pa_unplaced_correct": 0,
            "pa_unplaced_total": 0,
            "pa_unplaced": None,
            "pa_unplaced_micro": None,
            "pa_unplaced_macro": None,
            "pa_unplaced_sum": 0.0,
            "pa_unplaced_count": 0,
            "pa_top2_correct": 0,
            "pa_top2_total": 0,
            "pa_top2": None,
            "pa_top3_correct": 0,
            "pa_top3_total": 0,
            "pa_top3": None,
            "pa_parsec_top2_sum": 0.0,
            "pa_parsec_top2_count": 0,
            "pa_parsec_top2": None,
            "pa_parsec_top3_sum": 0.0,
            "pa_parsec_top3_count": 0,
            "pa_parsec_top3": None,
        }
    )

    # overall running sums
    sed_sum = 0.0
    igo_sum = 0.0
    pa_correct_sum = 0
    pa_total_sum = 0
    parsec_sum = 0.0
    parsec_count = 0
    parsec_correct_sum = 0
    parsec_total_sum = 0
    pa_unplaced_correct_sum = 0
    pa_unplaced_total_sum = 0
    pa_sum = 0.0
    pa_count = 0
    pa_unplaced_sum = 0.0
    pa_unplaced_count = 0
    pa_top2_correct_sum = 0
    pa_top2_total_sum = 0
    pa_top3_correct_sum = 0
    pa_top3_total_sum = 0
    parsec_top2_sum = 0.0
    parsec_top2_count = 0
    parsec_top3_sum = 0.0
    parsec_top3_count = 0

    for r in rows:
        sed = r["sed"]
        igo = r["igo"]
        pa_correct = r["pa_correct"]
        pa_total = r["pa_total"]
        prof = r["profile_type"]
        k = r["actionable_n"]
        modecat = r["mode_category"]
        pa_parsec = r.get("pa_parsec_style")
        pa_parsec_correct = r.get("pa_parsec_correct", 0)
        pa_parsec_total = r.get("pa_parsec_total", 0)
        pa_unplaced = r.get("pa_unplaced")
        pa_unplaced_correct = r.get("pa_unplaced_correct", 0)
        pa_unplaced_total = r.get("pa_unplaced_total", 0)
        pa_top2 = r.get("pa_top2")
        pa_top2_correct = r.get("pa_top2_correct", 0)
        pa_top2_total = r.get("pa_top2_total", 0)
        pa_top3 = r.get("pa_top3")
        pa_top3_correct = r.get("pa_top3_correct", 0)
        pa_top3_total = r.get("pa_top3_total", 0)
        pa_parsec_top2 = r.get("pa_parsec_top2")
        pa_parsec_top3 = r.get("pa_parsec_top3")

        overall["n_files"] += 1
        sed_sum += sed
        igo_sum += igo
        pa_correct_sum += pa_correct
        pa_total_sum += pa_total
        if pa_total > 0:
            pa_sum += pa_correct / pa_total
            pa_count += 1
        if pa_parsec is not None:
            parsec_sum += pa_parsec
            parsec_count += 1
        parsec_correct_sum += int(pa_parsec_correct)
        parsec_total_sum += int(pa_parsec_total)
        pa_unplaced_correct_sum += pa_unplaced_correct
        pa_unplaced_total_sum += pa_unplaced_total
        if pa_unplaced_total > 0:
            pa_unplaced_sum += pa_unplaced_correct / pa_unplaced_total
            pa_unplaced_count += 1
        pa_top2_correct_sum += pa_top2_correct
        pa_top2_total_sum += pa_top2_total
        pa_top3_correct_sum += pa_top3_correct
        pa_top3_total_sum += pa_top3_total
        if pa_parsec_top2 is not None:
            parsec_top2_sum += pa_parsec_top2
            parsec_top2_count += 1
        if pa_parsec_top3 is not None:
            parsec_top3_sum += pa_parsec_top3
            parsec_top3_count += 1

        # by profile
        bp = by_profile[prof]
        bp["n_files"] += 1
        bp["sed_sum"] += sed
        bp["igo_sum"] += igo
        bp["pa_correct"] += pa_correct
        bp["pa_total"] += pa_total
        if pa_total > 0:
            bp["pa_sum"] += pa_correct / pa_total
            bp["pa_count"] += 1
        if pa_parsec is not None:
            bp["pa_parsec_sum"] += pa_parsec
            bp["pa_parsec_count"] += 1
        bp["pa_parsec_correct"] += int(pa_parsec_correct)
        bp["pa_parsec_total"] += int(pa_parsec_total)
        bp["pa_unplaced_correct"] += pa_unplaced_correct
        bp["pa_unplaced_total"] += pa_unplaced_total
        if pa_unplaced_total > 0:
            bp["pa_unplaced_sum"] += pa_unplaced_correct / pa_unplaced_total
            bp["pa_unplaced_count"] += 1
        bp["pa_top2_correct"] += pa_top2_correct
        bp["pa_top2_total"] += pa_top2_total
        bp["pa_top3_correct"] += pa_top3_correct
        bp["pa_top3_total"] += pa_top3_total
        if pa_parsec_top2 is not None:
            bp["pa_parsec_top2_sum"] += pa_parsec_top2
            bp["pa_parsec_top2_count"] += 1
        if pa_parsec_top3 is not None:
            bp["pa_parsec_top3_sum"] += pa_parsec_top3
            bp["pa_parsec_top3_count"] += 1
        # histogram actionable
        hist = bp.get("actionable_hist", {})
        hist[k] = hist.get(k, 0) + 1
        bp["actionable_hist"] = hist

        # by actionable_n
        ba = by_actionable[k]
        ba["n_files"] += 1
        ba["sed_sum"] += sed
        ba["igo_sum"] += igo
        ba["pa_correct"] += pa_correct
        ba["pa_total"] += pa_total
        if pa_total > 0:
            ba["pa_sum"] += pa_correct / pa_total
            ba["pa_count"] += 1
        if pa_parsec is not None:
            ba["pa_parsec_sum"] += pa_parsec
            ba["pa_parsec_count"] += 1
        ba["pa_parsec_correct"] += int(pa_parsec_correct)
        ba["pa_parsec_total"] += int(pa_parsec_total)
        ba["pa_unplaced_correct"] += pa_unplaced_correct
        ba["pa_unplaced_total"] += pa_unplaced_total
        if pa_unplaced_total > 0:
            ba["pa_unplaced_sum"] += pa_unplaced_correct / pa_unplaced_total
            ba["pa_unplaced_count"] += 1
        ba["pa_top2_correct"] += pa_top2_correct
        ba["pa_top2_total"] += pa_top2_total
        ba["pa_top3_correct"] += pa_top3_correct
        ba["pa_top3_total"] += pa_top3_total
        if pa_parsec_top2 is not None:
            ba["pa_parsec_top2_sum"] += pa_parsec_top2
            ba["pa_parsec_top2_count"] += 1
        if pa_parsec_top3 is not None:
            ba["pa_parsec_top3_sum"] += pa_parsec_top3
            ba["pa_parsec_top3_count"] += 1

        # by mode category
        bm = by_modecat[modecat]
        bm["n_files"] += 1
        bm["sed_sum"] += sed
        bm["igo_sum"] += igo
        bm["pa_correct"] += pa_correct
        bm["pa_total"] += pa_total
        if pa_total > 0:
            bm["pa_sum"] += pa_correct / pa_total
            bm["pa_count"] += 1
        if pa_parsec is not None:
            bm["pa_parsec_sum"] += pa_parsec
            bm["pa_parsec_count"] += 1
        bm["pa_parsec_correct"] += int(pa_parsec_correct)
        bm["pa_parsec_total"] += int(pa_parsec_total)
        bm["pa_unplaced_correct"] += pa_unplaced_correct
        bm["pa_unplaced_total"] += pa_unplaced_total
        if pa_unplaced_total > 0:
            bm["pa_unplaced_sum"] += pa_unplaced_correct / pa_unplaced_total
            bm["pa_unplaced_count"] += 1
        bm["pa_top2_correct"] += pa_top2_correct
        bm["pa_top2_total"] += pa_top2_total
        bm["pa_top3_correct"] += pa_top3_correct
        bm["pa_top3_total"] += pa_top3_total
        if pa_parsec_top2 is not None:
            bm["pa_parsec_top2_sum"] += pa_parsec_top2
            bm["pa_parsec_top2_count"] += 1
        if pa_parsec_top3 is not None:
            bm["pa_parsec_top3_sum"] += pa_parsec_top3
            bm["pa_parsec_top3_count"] += 1

    # finalize overall
    if overall["n_files"] > 0:
        overall["sed_mean"] = sed_sum / overall["n_files"]
        overall["igo_mean"] = igo_sum / overall["n_files"]
        overall["pa"] = _agg_finalize_pa(pa_correct_sum, pa_total_sum)
        overall["pa_micro"] = overall["pa"]
        overall["pa_macro"] = (pa_sum / pa_count) if pa_count > 0 else None
        if parsec_count > 0:
            overall["pa_parsec_style"] = parsec_sum / parsec_count
        overall["pa_parsec_macro"] = overall["pa_parsec_style"]
        overall["pa_parsec_micro"] = _agg_finalize_pa(
            parsec_correct_sum, parsec_total_sum
        )
        overall["pa_unplaced"] = _agg_finalize_pa(
            pa_unplaced_correct_sum, pa_unplaced_total_sum
        )
        overall["pa_unplaced_micro"] = overall["pa_unplaced"]
        overall["pa_unplaced_macro"] = (
            (pa_unplaced_sum / pa_unplaced_count) if pa_unplaced_count > 0 else None
        )
        overall["unplaced_ratio"] = _agg_finalize_pa(
            pa_unplaced_total_sum, pa_total_sum
        )
        overall["pa_top2"] = _agg_finalize_pa(pa_top2_correct_sum, pa_top2_total_sum)
        overall["pa_top3"] = _agg_finalize_pa(pa_top3_correct_sum, pa_top3_total_sum)
        if parsec_top2_count > 0:
            overall["pa_parsec_top2"] = parsec_top2_sum / parsec_top2_count
        if parsec_top3_count > 0:
            overall["pa_parsec_top3"] = parsec_top3_sum / parsec_top3_count

    # finalize groups
    def _finalize_group(d: Dict[str, Any]):
        if d["n_files"] > 0:
            d["sed_mean"] = d["sed_sum"] / d["n_files"]
            d["igo_mean"] = d["igo_sum"] / d["n_files"]
            d["pa"] = _agg_finalize_pa(d["pa_correct"], d["pa_total"])
            d["pa_micro"] = d["pa"]
            d["pa_macro"] = (
                (d.get("pa_sum", 0.0) / d.get("pa_count", 0))
                if d.get("pa_count", 0) > 0
                else None
            )
            if d.get("pa_parsec_count", 0) > 0:
                d["pa_parsec_style"] = d["pa_parsec_sum"] / d["pa_parsec_count"]
            d["pa_parsec_macro"] = d.get("pa_parsec_style")
            d["pa_parsec_micro"] = _agg_finalize_pa(
                d.get("pa_parsec_correct", 0), d.get("pa_parsec_total", 0)
            )
            d["pa_unplaced"] = _agg_finalize_pa(
                d.get("pa_unplaced_correct", 0), d.get("pa_unplaced_total", 0)
            )
            d["pa_unplaced_micro"] = d.get("pa_unplaced")
            d["pa_unplaced_macro"] = (
                (d.get("pa_unplaced_sum", 0.0) / d.get("pa_unplaced_count", 0))
                if d.get("pa_unplaced_count", 0) > 0
                else None
            )
            d["unplaced_ratio"] = _agg_finalize_pa(
                d.get("pa_unplaced_total", 0), d.get("pa_total", 0)
            )
            d["pa_top2"] = _agg_finalize_pa(
                d.get("pa_top2_correct", 0), d.get("pa_top2_total", 0)
            )
            d["pa_top3"] = _agg_finalize_pa(
                d.get("pa_top3_correct", 0), d.get("pa_top3_total", 0)
            )
            if d.get("pa_parsec_top2_count", 0) > 0:
                d["pa_parsec_top2"] = (
                    d["pa_parsec_top2_sum"] / d["pa_parsec_top2_count"]
                )
            if d.get("pa_parsec_top3_count", 0) > 0:
                d["pa_parsec_top3"] = (
                    d["pa_parsec_top3_sum"] / d["pa_parsec_top3_count"]
                )
        # clean sums
        d.pop("sed_sum", None)
        d.pop("igo_sum", None)
        d.pop("pa_sum", None)
        d.pop("pa_count", None)
        d.pop("pa_parsec_sum", None)
        d.pop("pa_parsec_count", None)
        d.pop("pa_parsec_correct", None)
        d.pop("pa_parsec_total", None)
        d.pop("pa_unplaced_correct", None)
        d.pop("pa_unplaced_total", None)
        d.pop("pa_unplaced_sum", None)
        d.pop("pa_unplaced_count", None)
        d.pop("pa_top2_correct", None)
        d.pop("pa_top2_total", None)
        d.pop("pa_top3_correct", None)
        d.pop("pa_top3_total", None)
        d.pop("pa_parsec_top2_sum", None)
        d.pop("pa_parsec_top2_count", None)
        d.pop("pa_parsec_top3_sum", None)
        d.pop("pa_parsec_top3_count", None)

    for k, v in by_profile.items():
        _finalize_group(v)
    for k, v in by_actionable.items():
        _finalize_group(v)
    for k, v in by_modecat.items():
        _finalize_group(v)

    return {
        "overall": overall,
        "by_profile": dict(by_profile),
        "by_actionable_n": dict(by_actionable),
        "by_mode_category": dict(by_modecat),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results",
        required=True,
        help="Dossier racine des .pkl de prédictions (récursif)",
    )
    ap.add_argument("--out", required=True, help="Dossier de sortie des métriques")
    ap.add_argument(
        "--csv_name", default="metrics.csv", help="Nom du CSV combiné"
    )  # TO change
    ap.add_argument(
        "--summary_name",
        default="summary.json",
        help="Nom du JSON de synthèse",  # to change
    )
    args = ap.parse_args()

    results_dir = Path(args.results)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []

    for pkl_path in results_dir.rglob("*.pkl"):
        try:
            with pkl_path.open("rb") as f:
                rec = pkl.load(f)
        except Exception:
            continue

        pred = _safe_get(rec, "predicted")
        goal = _safe_get(rec, "goal")
        partial = _safe_get(rec, "partial")
        meta = _safe_get(rec, "meta", default={}) or {}

        # skip if incomplete
        if (
            not isinstance(pred, dict)
            or not isinstance(goal, dict)
            or not isinstance(partial, dict)
        ):
            continue

        # metrics
        sed, unmatched = compute_edit_distance_dict(pred, goal)
        igo = compute_igo_dict(pred, goal)
        pa_correct, pa_total = _pa_counts(pred, goal, partial)
        pa = (pa_correct / pa_total) if pa_total > 0 else None
        goal_removed_objs = _goal_removed_objects(goal, partial)
        goal_removed = len(goal_removed_objs)
        sed_parsec = sum(1 for obj, _ in unmatched if obj in goal_removed_objs)
        pa_parsec = (
            1.0 - (sed_parsec / goal_removed) if goal_removed > 0 else None
        )
        # Count-based variant (to allow micro aggregation).
        pa_parsec_correct = max(goal_removed - sed_parsec, 0)
        pa_parsec_total = goal_removed

        # PA restricted aux objets qui doivent rester UNPLACED (goal & partial unplaced)
        pred_map = _pred_goal_maps(pred)
        goal_map = _pred_goal_maps(goal)
        true_unplaced = _true_unplaced_objects(goal, partial)
        pa_unplaced_total = len(true_unplaced)
        pa_unplaced_correct = 0
        for o in true_unplaced:
            if pred_map.get(o) == goal_map.get(o):
                pa_unplaced_correct += 1
        pa_unplaced = (
            (pa_unplaced_correct / pa_unplaced_total) if pa_unplaced_total > 0 else None
        )

        # Top-k PA metrics (optionnels): nécessitent topk_predictions dans le record
        topk_dict = _safe_get(rec, "topk_predictions", default={}) or {}
        pa_top2_correct = pa_top2_total = 0
        pa_top3_correct = pa_top3_total = 0
        pa_top2 = pa_top3 = None
        pa_parsec_top2 = pa_parsec_top3 = None
        if isinstance(topk_dict, dict) and topk_dict:
            # candidats = objets actionnables
            p_unpl_key = _find_unplaced_key(partial.get("placements", {}))
            actionable = list(
                _safe_get(partial, "placements", p_unpl_key, default=[]) or []
            )
            goal_removed_set = goal_removed_objs

            # PA@k sur tous les actionnables
            for o in actionable:
                goal_surf = goal_map.get(o)
                if goal_surf is None:
                    continue
                top_list = topk_dict.get(o) or []
                if goal_surf in top_list[:2]:
                    pa_top2_correct += 1
                if goal_surf in top_list[:3]:
                    pa_top3_correct += 1
            pa_top2_total = len(actionable)
            pa_top3_total = len(actionable)
            if pa_top2_total > 0:
                pa_top2 = pa_top2_correct / pa_top2_total
            if pa_top3_total > 0:
                pa_top3 = pa_top3_correct / pa_top3_total

            # PA_parsec-style @k: restreint aux objets à replacer (goal_removed_objs)
            parsec_candidates = [o for o in actionable if o in goal_removed_set]
            if parsec_candidates:
                correct_top2 = correct_top3 = 0
                for o in parsec_candidates:
                    goal_surf = goal_map.get(o)
                    if goal_surf is None:
                        continue
                    top_list = topk_dict.get(o) or []
                    if goal_surf in top_list[:2]:
                        correct_top2 += 1
                    if goal_surf in top_list[:3]:
                        correct_top3 += 1
                pa_parsec_top2 = correct_top2 / len(parsec_candidates)
                pa_parsec_top3 = correct_top3 / len(parsec_candidates)

        # metas
        scenario_id = rec.get("scenario_id") or meta.get("scenario_id") or pkl_path.stem
        user_id = meta.get("user_id")
        env_id = meta.get("env_id")
        mode = meta.get("mode") or ""
        mode_cat = _mode_category(mode)
        profile = _profile_of(rec, pkl_path)
        actionable = _actionable_n(partial)
        gt_total_pairs = meta.get("gt_total_pairs")

        rows.append(
            {
                "scenario_id": scenario_id,
                "user_id": user_id,
                "env_id": env_id,
                "profile_type": profile,
                "mode": mode,
                "mode_category": mode_cat,
                "actionable_n": actionable,
                "sed": int(sed),
                "sed_parsec": int(sed_parsec),
                "igo": int(igo),
                "pa": None if pa is None else float(pa),
                "pa_parsec_style": None if pa_parsec is None else float(pa_parsec),
                "pa_parsec_correct": int(pa_parsec_correct),
                "pa_parsec_total": int(pa_parsec_total),
                "pa_correct": int(pa_correct),
                "pa_total": int(pa_total),
                "pa_unplaced": None if pa_unplaced is None else float(pa_unplaced),
                "pa_unplaced_correct": int(pa_unplaced_correct),
                "pa_unplaced_total": int(pa_unplaced_total),
                "pa_top2": None if pa_top2 is None else float(pa_top2),
                "pa_top2_correct": int(pa_top2_correct),
                "pa_top2_total": int(pa_top2_total),
                "pa_top3": None if pa_top3 is None else float(pa_top3),
                "pa_top3_correct": int(pa_top3_correct),
                "pa_top3_total": int(pa_top3_total),
                "pa_parsec_top2": None
                if pa_parsec_top2 is None
                else float(pa_parsec_top2),
                "pa_parsec_top3": None
                if pa_parsec_top3 is None
                else float(pa_parsec_top3),
                "gt_total_pairs": (
                    int(gt_total_pairs)
                    if isinstance(gt_total_pairs, int)
                    else gt_total_pairs
                ),
                "file": str(pkl_path.relative_to(results_dir)),
            }
        )

    # 1) CSV combiné
    out_csv = out_dir / args.csv_name
    _csv_write(rows, out_csv)

    # 2) JSON de synthèse (global, par profil, par #actionnables, par catégorie de mode)
    summary = _summarize(rows)
    out_json = out_dir / args.summary_name
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"✅ Wrote per-scenario metrics: {out_csv}")
    print(f"✅ Wrote aggregated summary:   {out_json}")


if __name__ == "__main__":
    main()
