from typing import Dict, List, Tuple
import numpy as np
import scipy.optimize as spo
from pathlib import Path
import pickle as pkl, json


def _ensure_keys(
    pred_surf: Dict[str, List[str]], goal_surf: Dict[str, List[str]]
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], List[str]]:
    """Aligne les surfaces (ajoute listes vides manquantes) et renvoie l'ordre de surfaces."""
    all_keys = sorted(set(pred_surf.keys()) | set(goal_surf.keys()))
    for k in all_keys:
        pred_surf.setdefault(k, [])
        goal_surf.setdefault(k, [])
    return pred_surf, goal_surf, all_keys


def compute_edit_distance_dict(
    predicted_scene: Dict, goal_scene: Dict
) -> Tuple[int, List[Tuple[str, str]]]:
    """Nombre d'objets mal placés (= présents sur surface_pred mais pas sur surface_goal), + détails."""
    pred = dict(predicted_scene["placements"])
    goal = dict(goal_scene["placements"])
    pred, goal, keys = _ensure_keys(pred, goal)
    # Vérifier sets d’objets identiques (sinon c’est un problème de données)
    pred_objs = sorted([o for k in keys for o in pred[k]])
    goal_objs = sorted([o for k in keys for o in goal[k]])
    if pred_objs != goal_objs:
        # on peut lever, ou tolérer; ici on tolère mais on borne aux objets communs
        pass
    edit = 0
    unmatched_details = []
    for k in keys:
        # objets présents sur k dans pred mais absents de k dans goal
        missing = [o for o in pred[k] if o not in goal[k]]
        edit += len(missing)
        unmatched_details.extend([(o, k) for o in missing])
    return int(edit), unmatched_details


def compute_ipc_dict(predicted_scene: Dict, goal_scene: Dict) -> int:
    """Nombre d'objets (uniques) mal placés (peu importe la surface)."""
    _, unmatched = compute_edit_distance_dict(predicted_scene, goal_scene)
    return len(set(obj for obj, _ in unmatched))


def _clusters_from_scene(scene: Dict) -> List[List[str]]:
    """Liste de clusters (un cluster = liste d'objets sur une surface différente d'UNPLACED)."""
    clusters = []
    for surf, objs in scene["placements"].items():
        if surf.startswith("UNPLACED_default_"):
            continue
        clusters.append(list(objs))
    return clusters


def compute_igo_dict(predicted_scene: Dict, goal_scene: Dict) -> int:
    """Incorrectly Grouped Objects (IGO) via assignment de clusters (Jaccard-like)."""
    goal_clusters = _clusters_from_scene(goal_scene)
    pred_clusters = _clusters_from_scene(predicted_scene)
    if not goal_clusters and not pred_clusters:
        return 0
    if not goal_clusters or not pred_clusters:
        # tous les objets considérés "mal groupés"
        total = sum(len(c) for c in (goal_clusters or pred_clusters))
        return int(total)

    m, n = len(goal_clusters), len(pred_clusters)
    dist = np.zeros((m, n), dtype=int)
    for i, gc in enumerate(goal_clusters):
        set_gc = set(gc)
        for j, pc in enumerate(pred_clusters):
            set_pc = set(pc)
            # nombre d'objets de gc absents de pc (même logique que utils_eval)
            dist[i, j] = len([o for o in gc if o not in set_pc])

    rows, cols = spo.linear_sum_assignment(dist, maximize=False)
    igo = int(dist[rows, cols].sum())
    return igo


# def compute_eval_metrics_dict(
#     predicted_scene: Dict, goal_scene: Dict
# ) -> Tuple[int, int, int]:
#     """Compat layer: renvoie (edit_distance, igo, ipc) sur dicts."""
#     edit, _ = compute_edit_distance_dict(predicted_scene, goal_scene)
#     ipc = compute_ipc_dict(predicted_scene, goal_scene)
#     igo = compute_igo_dict(predicted_scene, goal_scene)
#     return edit, igo, ipc


def compute_edit_igo_dict(predicted_scene: Dict, goal_scene: Dict):
    edit, _ = compute_edit_distance_dict(predicted_scene, goal_scene)
    igo = compute_igo_dict(predicted_scene, goal_scene)
    return edit, igo


# --- New: PA by scenario (actionable = objects in partial[UNPLACED]) ---
def compute_pa_single(predicted_scene: Dict, goal_scene: Dict, partial_scene: Dict):
    pred = (predicted_scene or {}).get("placements", {})
    goal = (goal_scene or {}).get("placements", {})
    partial = (partial_scene or {}).get("placements", {})
    if (
        not isinstance(pred, dict)
        or not isinstance(goal, dict)
        or not isinstance(partial, dict)
    ):
        return None

    pk = _find_unplaced_key(partial)
    actionable = list(partial.get(pk, []))

    # maps objet -> surface
    pred_map = {o: s for s, objs in pred.items() for o in objs}
    goal_map = {o: s for s, objs in goal.items() for o in objs}

    total = len(actionable)
    if total == 0:
        return None

    correct = sum(1 for o in actionable if pred_map.get(o) == goal_map.get(o))
    return correct / total


def pkl_to_json(in_pkl_path, out_json_path):
    """python -c "from utils.utils_eval_custom import pkl_to_json; pkl_to_json('in.pkl','out.json')" """

    with open(in_pkl_path, "rb") as f:
        obj = pkl.load(f)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def _find_unplaced_key(placements: dict) -> str:
    for k in placements or {}:
        if isinstance(k, str) and k.startswith("UNPLACED_default_"):
            return k
    return "UNPLACED_default_0_unplaced"


def compute_pa_over_dir(results_dir: str):
    """
    Placement Accuracy (PA) sur tous les .pkl d'un dossier (récursif),
    évaluée UNIQUEMENT sur les objets sur lesquels le modèle peut agir :
      actionable = objets dans partial[UNPLACED].
    Correct si pred_surface(obj) == goal_surface(obj).
    Retourne: {"overall": {...}, "by_profile": {...}}.
    """
    results_dir = Path(results_dir)
    overall_correct = overall_total = 0
    by_profile = {}

    for pkl_path in results_dir.rglob("*.pkl"):
        try:
            with pkl_path.open("rb") as f:
                rec = pkl.load(f)
        except Exception:
            continue

        pred = (rec.get("predicted") or {}).get("placements")
        goal = (rec.get("goal") or {}).get("placements")
        partial = (rec.get("partial") or {}).get("placements")
        if (
            not isinstance(pred, dict)
            or not isinstance(goal, dict)
            or not isinstance(partial, dict)
        ):
            continue

        # maps objet -> surface
        pred_map = {o: s for s, objs in pred.items() for o in objs}
        goal_map = {o: s for s, objs in goal.items() for o in objs}

        # objets actionnables = UNPLACED(partial)
        pk = _find_unplaced_key(partial)
        actionable = list(partial.get(pk, []))

        correct = sum(1 for o in actionable if pred_map.get(o) == goal_map.get(o))
        total = len(actionable)

        overall_correct += correct
        overall_total += total

        profile = rec.get("meta", {}).get("profile_type") or pkl_path.parent.name
        stat = by_profile.setdefault(profile, {"correct": 0, "total": 0, "files": 0})
        stat["correct"] += correct
        stat["total"] += total
        stat["files"] += 1

    def _pack(c, t):
        return {"pa": (c / t) if t else None, "n_correct": c, "n_total": t}

    return {
        "overall": _pack(overall_correct, overall_total),
        "by_profile": {
            k: (_pack(v["correct"], v["total"]) | {"n_files": v["files"]})
            for k, v in by_profile.items()
        },
    }
