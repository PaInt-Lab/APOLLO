#!/usr/bin/env python3
"""User-only *object-level* router to combine local + LLM predictions.

This is a PARSEC-adapted copy of the LLMProfiler stress-test router.
It mixes Model A and Model B *within the same scene*:
  - for "confident" objects, keep Model A's decision
  - for the remaining objects, take Model B's decision.

Important:
  - Routing uses only the current scene inputs and Model A's own per-object
    confidence stats for this scene (no cross-user/env calibration).
  - Inputs are PARSEC *evaluated* folders containing fold_k/predictions.pkl.
  - Output is a flat responses folder of per-scene PKLs, compatible with
    evaluate_paintMLP.py (which will recompute metrics).
"""

from __future__ import annotations

import argparse
import pickle as pkl
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def _load_pkl(path: Path) -> Dict[str, Any]:
    with path.open("rb") as f:
        return pkl.load(f)


def _write_pkl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pkl.dump(record, f, protocol=pkl.HIGHEST_PROTOCOL)


def _find_predictions_pkls(root: Path) -> List[Path]:
    # Accept either:
    #   <root>/fold_k/predictions.pkl
    # or a direct predictions.pkl.
    if (root / "predictions.pkl").exists():
        return [root / "predictions.pkl"]
    out: List[Path] = []
    for fold in ("fold_1", "fold_2", "fold_3"):
        p = root / fold / "predictions.pkl"
        if p.exists():
            out.append(p)
    return out


def _index_by_scene_id(root: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for p in _find_predictions_pkls(root):
        d = _load_pkl(p)
        if not isinstance(d, dict):
            continue
        for sid, rec in d.items():
            if not isinstance(sid, str) or not isinstance(rec, dict):
                continue
            out[sid] = rec
    return out


def _scene_object_map(scene: List[Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for surf in scene:
        sname = getattr(surf, "name", None)
        for obj in getattr(surf, "objects_on_surface", []) or []:
            oid = getattr(obj, "object_id", None)
            if oid is None:
                continue
            out[str(oid)] = str(sname)
    return out


def _predicted_obj_to_surface(rec: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Map object -> predicted surface from rec['predicted_scene']."""
    if not isinstance(rec, dict):
        return {}
    predicted = rec.get("predicted_scene")
    if not isinstance(predicted, list):
        return {}
    return _scene_object_map(predicted)


def _is_unplaced_surface(sname: Optional[str]) -> bool:
    # PARSEC scene struct uses a dedicated surface named "unplaced_surface".
    return bool(isinstance(sname, str) and (sname == "unplaced_surface" or sname.startswith("UNPLACED_default_")))


def _actionable_object_ids(partial_scene: List[Any]) -> List[str]:
    if not isinstance(partial_scene, list) or not partial_scene:
        return []
    last = partial_scene[-1]
    objs = getattr(last, "objects_on_surface", []) or []
    out: List[str] = []
    for o in objs:
        oid = getattr(o, "object_id", None)
        if oid is None:
            continue
        out.append(str(oid))
    return out


def _select_uncertain_objects(
    actionables: List[str],
    conf_by_object: Dict[str, Dict[str, Any]],
    margin_threshold: float,
    unplaced_prob_threshold: float,
    max_objects_to_route: int,
) -> Tuple[Set[str], Dict[str, str]]:
    """Return (uncertain_objects, chosen_local_surface_by_object).

    - If local is confident UNPLACED (unplaced_prob >= threshold) => keep local abstention.
    - Else if local margin >= threshold => keep local top1 surface (unless it is UNPLACED).
    - Else => uncertain => route to Model B.

    Note: On PARSEC, unplaced_prob is typically None (no UNPLACED label).
    """
    chosen_local: Dict[str, str] = {}
    uncertain: Set[str] = set()

    # First pass: decide per object.
    margins_for_routing: List[Tuple[float, str]] = []
    for o in actionables:
        c = conf_by_object.get(o)
        if not isinstance(c, dict):
            uncertain.add(o)
            continue
        top1_surface = c.get("top1_surface")
        margin = float(c.get("margin", 0.0))
        unplaced_prob = c.get("unplaced_prob")
        unplaced_prob_f = float(unplaced_prob) if unplaced_prob is not None else None

        # Confident abstention.
        if unplaced_prob_f is not None and unplaced_prob_f >= unplaced_prob_threshold:
            chosen_local[o] = "UNPLACED"
            continue

        # Confident placement.
        if margin >= margin_threshold and isinstance(top1_surface, str):
            if _is_unplaced_surface(top1_surface):
                chosen_local[o] = "UNPLACED"
            else:
                chosen_local[o] = top1_surface
            continue

        # Uncertain -> candidate to route.
        uncertain.add(o)
        margins_for_routing.append((margin, o))

    # Optional cap: only route the K most-uncertain objects (smallest margins).
    if max_objects_to_route > 0 and len(uncertain) > max_objects_to_route:
        margins_for_routing.sort(key=lambda t: t[0])  # ascending margin = most uncertain
        keep = {o for _, o in margins_for_routing[:max_objects_to_route]}
        # The objects not kept fall back to local best-effort (top1).
        drop = uncertain - keep
        for o in drop:
            c = conf_by_object.get(o, {})
            top1_surface = c.get("top1_surface")
            if isinstance(top1_surface, str) and not _is_unplaced_surface(top1_surface):
                chosen_local[o] = top1_surface
            else:
                chosen_local[o] = "UNPLACED"
        uncertain = keep

    return uncertain, chosen_local


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model_a_pred",
        required=True,
        help="PARSEC evaluated folder for Model A (local). Must contain fold_k/predictions.pkl.",
    )
    ap.add_argument(
        "--model_b_pred",
        required=True,
        help="PARSEC evaluated folder for Model B (LLM). Must contain fold_k/predictions.pkl.",
    )
    ap.add_argument(
        "--out",
        required=True,
        help="Output responses folder for the hybrid (flat scene_id.pkl), compatible with evaluate_paintMLP.py",
    )
    ap.add_argument(
        "--parsec_repo",
        type=str,
        default=None,
        help="Path to PARSEC repo root (must contain utils/) for unpickling predictions.pkl.",
    )
    ap.add_argument(
        "--margin_threshold",
        type=float,
        default=0.05,
        help="Keep local placement for an object if its margin >= this.",
    )
    ap.add_argument(
        "--unplaced_prob_threshold",
        type=float,
        default=0.80,
        help="Keep local abstention for an object if unplaced_prob >= this.",
    )
    ap.add_argument(
        "--max_objects_to_route",
        type=int,
        default=0,
        help="Optional cap per scene: route at most K objects to Model B (0 = no cap).",
    )
    ap.add_argument(
        "--allow_missing_model_b",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If true, keep Model A output when a scene is missing in Model B.",
    )
    args = ap.parse_args()

    if args.parsec_repo:
        sys.path.insert(0, args.parsec_repo)

    try:
        from utils import utils_eval  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Could not import PARSEC utils. Run from the PARSEC env and/or pass --parsec_repo."
        ) from e

    a_root = Path(args.model_a_pred)
    b_root = Path(args.model_b_pred)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    a_index = _index_by_scene_id(a_root)
    b_index = _index_by_scene_id(b_root)
    sids = sorted(a_index.keys())
    if not sids:
        raise FileNotFoundError(f"No predictions found under {a_root}")

    scenes_with_any_b = 0
    objs_routed = 0
    objs_total = 0
    missing_b = 0
    written = 0

    for sid in sids:
        rec_a = a_index[sid]
        rec_b = b_index.get(sid)
        if rec_b is None:
            missing_b += 1
            if not args.allow_missing_model_b:
                raise FileNotFoundError(f"Missing Model B prediction for scene_id={sid}")

        partial_scene = rec_a.get("partial_scene")
        if not isinstance(partial_scene, list):
            continue

        actionables = _actionable_object_ids(partial_scene)
        objs_total += len(actionables)

        conf = rec_a.get("confidence") if isinstance(rec_a, dict) else None
        conf = conf if isinstance(conf, dict) else {}
        conf_by_object = conf.get("by_object")
        if not isinstance(conf_by_object, dict):
            raise ValueError(
                "Model A evaluated predictions do not contain per-object confidence. "
                "Re-run Model A with --log_confidence and re-evaluate with the patched evaluate_paintMLP.py."
            )

        uncertain, chosen_local = _select_uncertain_objects(
            actionables=actionables,
            conf_by_object=conf_by_object,  # type: ignore[arg-type]
            margin_threshold=float(args.margin_threshold),
            unplaced_prob_threshold=float(args.unplaced_prob_threshold),
            max_objects_to_route=int(args.max_objects_to_route),
        )

        if uncertain and rec_b is not None:
            scenes_with_any_b += 1
        objs_routed += len(uncertain)

        b_map = _predicted_obj_to_surface(rec_b)
        a_map = _predicted_obj_to_surface(rec_a)

        object_id_surface_tuples: List[Tuple[str, str]] = []
        used: Set[str] = set()

        # Apply confident local decisions.
        for o, sname in chosen_local.items():
            if o in used:
                continue
            used.add(o)
            if sname == "UNPLACED" or _is_unplaced_surface(sname):
                continue
            object_id_surface_tuples.append((o, sname))

        # Apply routed objects from Model B (fallback to Model A if missing).
        for o in uncertain:
            if o in used:
                continue
            used.add(o)
            sname = b_map.get(o) if rec_b is not None else None
            if sname is None:
                sname = a_map.get(o)
            if sname is None or _is_unplaced_surface(sname):
                continue
            object_id_surface_tuples.append((o, sname))

        predicted_scene = utils_eval.place_objects_in_scene(
            deepcopy(partial_scene),
            object_id_surface_tuples,
        )

        out_rec = {
            "scene_id": sid,
            "predicted": predicted_scene,
            "placements": object_id_surface_tuples,
            "router": {
                "policy": "object_margin",
                "margin_threshold": float(args.margin_threshold),
                "unplaced_prob_threshold": float(args.unplaced_prob_threshold),
                "max_objects_to_route": int(args.max_objects_to_route),
                "n_actionables": int(len(actionables)),
                "n_objects_routed_to_b": int(len(uncertain)),
                "routed_objects": sorted(list(uncertain))[:50],
            },
        }

        _write_pkl(out_root / f"{sid}.pkl", out_rec)
        written += 1

    scene_frac = scenes_with_any_b / float(len(sids))
    obj_frac = (objs_routed / float(objs_total)) if objs_total else 0.0
    print(f"✅ Wrote {written} hybrid PKLs to {out_root}")
    print(
        f"Scenes with any Model B objects: {scenes_with_any_b}/{len(sids)} ({scene_frac:.2%})"
    )
    print(f"Objects routed to Model B: {objs_routed}/{objs_total} ({obj_frac:.2%})")
    if missing_b:
        print(f"⚠️ Missing Model B scenes encountered: {missing_b}")


if __name__ == "__main__":
    main()
