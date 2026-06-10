"""User-only *object-level* router to combine local + LLM predictions.

Unlike `useronly_router_scene.py` (scene-level), this script can mix Model A and
Model B *within the same scenario*:
  - for "confident" objects, keep Model A's decision (often abstention / UNPLACED)
  - for the remaining objects, take Model B's decision.

This matches the intended deployment story:
  - run the local model first (cheap, controllable; good at abstention)
  - only "escalate" the uncertain objects (expensive LLM; strong at placement)

Important:
  - For now, we *reuse existing* Model B PKLs (full-scene predictions) and only
    keep B's decisions for the selected objects. In a real system you would
    call the LLM once with the subset of objects, optionally after applying the
    confident local placements to the partial scene.
  - Routing uses only scenario inputs (partial + observed) and Model A's own
    confidence stats for this scenario (no other scenes/users).
"""

from __future__ import annotations

import argparse
import pickle as pkl
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.contextsortlm import utils_contextsortlm_custom


def _find_unplaced_key(placements: Dict[str, List[str]]) -> Optional[str]:
    for key in placements.keys():
        if key.startswith("UNPLACED_default_"):
            return key
    return None


def actionable_objects(partial: Dict[str, Any]) -> List[str]:
    placements = partial.get("placements", {})
    if not isinstance(placements, dict):
        return []
    unplaced_key = _find_unplaced_key(placements)
    if unplaced_key is None:
        return []
    return list(placements.get(unplaced_key, []) or [])


def _load_pkl(path: Path) -> Dict[str, Any]:
    with path.open("rb") as f:
        return pkl.load(f)


def _write_pkl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pkl.dump(record, f, protocol=pkl.HIGHEST_PROTOCOL)


def _find_pkls(root: Path) -> List[Path]:
    return sorted([p for p in root.rglob("*.pkl") if p.is_file()])


def _index_by_scenario_id(root: Path) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for p in _find_pkls(root):
        try:
            rec = _load_pkl(p)
        except Exception:
            continue
        sid = rec.get("scenario_id") or p.stem
        if isinstance(sid, str):
            out[sid] = p
    return out


def _predicted_obj_to_surface(rec: Dict[str, Any]) -> Dict[str, str]:
    """Map object -> predicted surface from rec['predicted']['placements']."""
    predicted = rec.get("predicted", {}) if isinstance(rec, dict) else {}
    placements = predicted.get("placements", {}) if isinstance(predicted, dict) else {}
    if not isinstance(placements, dict):
        return {}
    out: Dict[str, str] = {}
    for sname, objs in placements.items():
        if not isinstance(sname, str) or not isinstance(objs, list):
            continue
        for oid in objs:
            out[str(oid)] = sname
    return out


def _is_unplaced_surface(sname: Optional[str]) -> bool:
    return bool(isinstance(sname, str) and sname.startswith("UNPLACED_default_"))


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
            # Keep UNPLACED (do not add to placements)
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
    ap.add_argument("--model_a_pred", required=True, help="Predictions folder for Model A (local)")
    ap.add_argument("--model_b_pred", required=True, help="Predictions folder for Model B (LLM)")
    ap.add_argument("--out", required=True, help="Output predictions folder for the hybrid")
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
        help="Optional cap per scenario: route at most K objects to Model B (0 = no cap).",
    )
    ap.add_argument(
        "--allow_missing_model_b",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If true, keep Model A output when a scenario is missing in Model B.",
    )
    args = ap.parse_args()

    a_root = Path(args.model_a_pred)
    b_root = Path(args.model_b_pred)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    a_index = _index_by_scenario_id(a_root)
    b_index = _index_by_scenario_id(b_root)
    sids = sorted(a_index.keys())
    if not sids:
        raise FileNotFoundError(f"No PKLs found under {a_root}")

    scenes_with_any_b = 0
    objs_routed = 0
    objs_total = 0
    missing_b = 0
    written = 0

    for sid in sids:
        a_path = a_index[sid]
        rec_a = _load_pkl(a_path)
        b_path = b_index.get(sid)
        if b_path is None:
            missing_b += 1
            if not args.allow_missing_model_b:
                raise FileNotFoundError(f"Missing Model B prediction for scenario_id={sid}")
            rec_b = None
        else:
            rec_b = _load_pkl(b_path)

        partial = rec_a.get("partial", {})
        actionables = actionable_objects(partial)
        objs_total += len(actionables)

        conf = rec_a.get("confidence") if isinstance(rec_a, dict) else None
        conf = conf if isinstance(conf, dict) else {}
        conf_by_object = conf.get("by_object")
        if not isinstance(conf_by_object, dict):
            raise ValueError(
                "Model A PKLs do not contain per-object confidence. "
                "Re-run Model A with `--log_confidence` using the updated code."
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

        b_map = _predicted_obj_to_surface(rec_b) if rec_b is not None else {}

        placements: Dict[str, List[str]] = defaultdict(list)
        used: Set[str] = set()

        # Apply confident local decisions (placements only; abstention keeps them in UNPLACED).
        for o, sname in chosen_local.items():
            if o in used:
                continue
            used.add(o)
            if sname == "UNPLACED":
                continue
            placements[sname].append(o)

        # Apply routed objects from Model B.
        for o in uncertain:
            if o in used:
                continue
            used.add(o)
            sname = b_map.get(o)
            if sname is None or _is_unplaced_surface(sname):
                continue
            placements[sname].append(o)

        predicted_scene = utils_contextsortlm_custom.merge_partial_with_predictions(
            partial, placements
        )

        # Preserve layout of Model A for eval compatibility.
        rel = a_path.relative_to(a_root)
        out_path = out_root / rel

        out_rec = dict(rec_a)
        out_rec["model"] = (
            f"hybrid_router_useronly_object__{rec_a.get('model','A')}__"
            f"{(rec_b.get('model') if rec_b else 'B')}"
        )
        out_rec["predicted"] = predicted_scene
        out_rec["placements_made"] = dict(placements)
        out_rec["topk_predictions"] = rec_a.get("topk_predictions", {})
        out_rec["router"] = {
            "policy": "object_margin",
            "margin_threshold": float(args.margin_threshold),
            "unplaced_prob_threshold": float(args.unplaced_prob_threshold),
            "max_objects_to_route": int(args.max_objects_to_route),
            "n_actionables": int(len(actionables)),
            "n_objects_routed_to_b": int(len(uncertain)),
            "routed_objects": sorted(list(uncertain))[:50],  # avoid huge blobs
        }
        _write_pkl(out_path, out_rec)
        written += 1

    scene_frac = scenes_with_any_b / float(len(sids))
    obj_frac = (objs_routed / float(objs_total)) if objs_total else 0.0
    print(f"✅ Wrote {written} hybrid PKLs to {out_root}")
    print(f"Scenes with any Model B objects: {scenes_with_any_b}/{len(sids)} ({scene_frac:.2%})")
    print(f"Objects routed to Model B: {objs_routed}/{objs_total} ({obj_frac:.2%})")
    if missing_b:
        print(f"⚠️ Missing Model B PKLs encountered: {missing_b}")


if __name__ == "__main__":
    main()

