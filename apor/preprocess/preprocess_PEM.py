# preprocess_PEM.py
"""Preprocess filtered dataset into scenarios compatible with PEM.

This mirrors preprocess_contextsortlm but also persists:
  * object vocabulary (either from data/objects/objects.json or dataset union)
  * list of usable surfaces per (user_id, env_id) group
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle as pkl
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def load_filtered_pickle(pkl_path: Path) -> List[Dict[str, Any]]:
    with pkl_path.open("rb") as f:
        return pkl.load(f)


def load_object_vocab(objects_path: Path) -> List[str]:
    if not objects_path.exists():
        return []
    with objects_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    objs = payload.get("objects", [])
    names = []
    for entry in objs:
        name = entry.get("name") if isinstance(entry, dict) else None
        if isinstance(name, str):
            names.append(name)
    return names


def strip_instance_suffix(name: str) -> str:
    return re.sub(r"_\d+$", "", name)


def dataset_object_vocab(scenes: List[Dict[str, Any]]) -> List[str]:
    names = []
    seen = set()
    for scene in scenes:
        for obj in scene.get("object_list", []) or []:
            if not isinstance(obj, dict):
                continue
            canonical = obj.get("canonical_name")
            if isinstance(canonical, str):
                name = canonical
            else:
                raw_name = obj.get("name")
                name = strip_instance_suffix(raw_name) if isinstance(raw_name, str) else None
            if isinstance(name, str) and name not in seen:
                names.append(name)
                seen.add(name)
    return names


def _canonicalize_to_base(name: str, base_set: Set[str]) -> str:
    if name in base_set:
        return name
    if "_" in name:
        prefix, suffix = name.rsplit("_", 1)
        if suffix.isdigit() and prefix in base_set:
            return prefix
    return name


def build_object_vocab(base: List[str], dataset_names: List[str]) -> List[str]:
    ordered: List[str] = []
    seen: Set[str] = set()
    base_set = set(base)

    for name in base:
        if name in seen:
            continue
        ordered.append(name)
        seen.add(name)

    for raw_name in dataset_names:
        name = _canonicalize_to_base(raw_name, base_set)
        if name in seen:
            continue
        ordered.append(name)
        seen.add(name)

    return ordered


def group_by_user_env(scenes: List[Dict[str, Any]]):
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for scene in scenes:
        key = (scene["user_id"], scene["env_id"])
        grouped.setdefault(key, []).append(scene)
    return grouped


def objects_list(scene: Dict[str, Any]) -> List[str]:
    return [
        obj["name"]
        for obj in scene.get("object_list", [])
        if isinstance(obj, dict) and isinstance(obj.get("name"), str)
    ]


def find_unplaced_key(placements: Dict[str, List[str]]) -> Optional[str]:
    for key in placements:
        if key.startswith("UNPLACED_default_"):
            return key
    return None


def non_unplaced_surfaces(placements: Dict[str, List[str]]) -> List[str]:
    return [
        surf for surf in placements.keys() if not surf.startswith("UNPLACED_default_")
    ]


def slim_arr(scene_like: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "scene_id": scene_like["scene_id"],
        "object_list": copy.deepcopy(scene_like["object_list"]),
        "placements": copy.deepcopy(scene_like["placements"]),
    }


def slim_from_parts(
    scene_id: str, object_list: List[Dict[str, Any]], placements: Dict[str, List[str]]
) -> Dict[str, Any]:
    return {
        "scene_id": scene_id,
        "object_list": copy.deepcopy(object_list),
        "placements": copy.deepcopy(placements),
    }


def collect_gt_pairs(goal_pl: Dict[str, List[str]]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for surf, objs in goal_pl.items():
        if surf.startswith("UNPLACED_default_"):
            continue
        for obj in objs:
            pairs.append((surf, obj))
    return pairs


def make_empty_partial(target: Dict[str, Any]) -> Dict[str, Any]:
    goal_pl = target["placements"]
    partial_pl = {surf: [] for surf in goal_pl.keys()}
    unplaced = find_unplaced_key(goal_pl)
    if unplaced is None:
        unplaced = "UNPLACED_default_0_unplaced"
        partial_pl[unplaced] = []
    all_objs = objects_list(target)
    partial_pl[unplaced] = list(all_objs)
    return slim_from_parts(
        scene_id=f"{target['scene_id']}__partial-empty",
        object_list=target["object_list"],
        placements=partial_pl,
    )


def make_gt_partial_with_k(
    target: Dict[str, Any], k: int, rng: random.Random
) -> Optional[Dict[str, Any]]:
    goal_pl = target["placements"]
    pairs = collect_gt_pairs(goal_pl)
    total = len(pairs)
    if k < 0:
        k = 0
    if k > total:
        return None

    rng.shuffle(pairs)
    keep = set(pairs[:k])

    partial_pl = {surf: [] for surf in goal_pl.keys()}
    unplaced = find_unplaced_key(goal_pl)
    if unplaced is None:
        unplaced = "UNPLACED_default_0_unplaced"
        partial_pl[unplaced] = []

    kept_objs = set()
    for surf, obj in keep:
        partial_pl[surf].append(obj)
        kept_objs.add(obj)

    all_objs = objects_list(target)
    for obj in all_objs:
        if obj not in kept_objs:
            partial_pl[unplaced].append(obj)

    # If no objects remain in UNPLACED, the partial scene is not a meaningful
    # placement task (nothing left to place) and downstream prompt builders
    # may fail. In that case, skip this variant.
    if not partial_pl.get(unplaced):
        return None

    return slim_from_parts(
        scene_id=f"{target['scene_id']}__partial-k{k}",
        object_list=target["object_list"],
        placements=partial_pl,
    )


def make_gt_partial_missing_1(
    target: Dict[str, Any], rng: random.Random
) -> Optional[Dict[str, Any]]:
    goal_pl = target["placements"]
    pairs = collect_gt_pairs(goal_pl)
    if not pairs:
        return None
    return make_gt_partial_with_k(target, len(pairs) - 1, rng)


def introduce_errors(
    partial_slim: Dict[str, Any],
    goal_slim: Dict[str, Any],
    errors_n: int,
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    partial_pl = partial_slim["placements"]
    goal_pl = goal_slim["placements"]

    unplaced = find_unplaced_key(partial_pl)
    if unplaced is None:
        return None

    obj_to_cur: Dict[str, str] = {}
    for surf, objs in partial_pl.items():
        if surf.startswith("UNPLACED_default_"):
            continue
        for obj in objs:
            obj_to_cur[obj] = surf

    if len(obj_to_cur) < errors_n:
        return None

    wrong_surfaces = non_unplaced_surfaces(partial_pl)
    if len(wrong_surfaces) <= 1:
        return None

    gt_obj_to_surf: Dict[str, str] = {}
    for surf, objs in goal_pl.items():
        if surf.startswith("UNPLACED_default_"):
            continue
        for obj in objs:
            gt_obj_to_surf[obj] = surf

    new_pl = copy.deepcopy(partial_pl)
    candidates = list(obj_to_cur.keys())
    rng.shuffle(candidates)
    chosen = candidates[:errors_n]

    for obj in chosen:
        cur_surf = obj_to_cur[obj]
        gt_surf = gt_obj_to_surf.get(obj)
        choices = [s for s in wrong_surfaces if s != gt_surf and s != cur_surf]
        if not choices:
            return None
        new_surf = rng.choice(choices)
        try:
            new_pl[cur_surf].remove(obj)
        except ValueError:
            return None
        new_pl.setdefault(new_surf, []).append(obj)

    return slim_from_parts(
        scene_id=partial_slim["scene_id"] + f"__err{errors_n}",
        object_list=partial_slim["object_list"],
        placements=new_pl,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Path to filtered_scenes.pkl")
    ap.add_argument("--out", required=True, help="Output folder for preprocessed data")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument(
        "--num_arr",
        type=int,
        default=6,
        help="Expected number of arrangements per (user, env) group.",
    )
    ap.add_argument(
        "--objects_json",
        type=str,
        default="data/objects/objects.json",
        help="Optional override for the canonical objects.json",
    )
    ap.add_argument(
        "--with_errs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include partials with injected errors",
    )
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenes = load_filtered_pickle(Path(args.dataset))

    base_vocab = load_object_vocab(Path(args.objects_json))
    dataset_vocab = dataset_object_vocab(scenes)
    object_vocab = build_object_vocab(base_vocab, dataset_vocab)

    grouped = group_by_user_env(scenes)

    scenarios: Dict[str, Dict[str, Any]] = {}
    surfaces_by_group: Dict[str, List[str]] = {}

    n_groups = 0
    skipped_groups = 0
    total_variants = 0
    skipped_variants = 0

    expected_group_size = args.num_arr
    expected_observed_count = max(expected_group_size - 1, 0)

    for (user_id, env_id), entries in grouped.items():
        if len(entries) != expected_group_size:
            skipped_groups += 1
            continue
        n_groups += 1

        group_key = f"{user_id}__{env_id}"
        surfaces_set = surfaces_by_group.setdefault(group_key, [])
        surf_holder = set(surfaces_set)

        pool = entries[:]
        rng.shuffle(pool)

        for target in pool:
            others = [
                scene for scene in pool if scene["scene_id"] != target["scene_id"]
            ]
            if len(others) != expected_observed_count:
                continue

            goal_slim = slim_arr(target)
            observed_arrs = [slim_arr(scene) for scene in others]
            observed_ids = [scene["scene_id"] for scene in others]

            for surf in non_unplaced_surfaces(goal_slim["placements"]):
                surf_holder.add(surf)

            variants: List[Tuple[str, Optional[Dict[str, Any]]]] = []
            variants.append(("empty", make_empty_partial(target)))

            for k in (5, 10, 15):
                variants.append(
                    (
                        f"partial_gt_placed{k}_correct",
                        make_gt_partial_with_k(target, k, rng),
                    )
                )

            variants.append(
                ("partial_gt_missing1_correct", make_gt_partial_missing_1(target, rng))
            )

            for k, err in ((5, 1), (10, 2), (15, 3)):
                base_partial = make_gt_partial_with_k(target, k, rng)
                partial_with_err = None
                if base_partial is not None:
                    partial_with_err = introduce_errors(
                        base_partial, goal_slim, err, rng
                    )
                variants.append((f"partial_gt_placed{k}_err{err}", partial_with_err))

            total_pairs = len(collect_gt_pairs(goal_slim["placements"]))

            for mode_name, partial_slim in variants:
                if partial_slim is None:
                    skipped_variants += 1
                    continue
                scenario_id = (
                    f"{target['user_id']}__{target['scene_id']}__mode-{mode_name}"
                )
                env_cfg = copy.deepcopy(target.get("env_config", {}))
                env_cfg.pop("object_list", None)

                scenarios[scenario_id] = {
                    "env_config": env_cfg,
                    "observed_arrangement_list": observed_arrs,
                    "partial": partial_slim,
                    "goal": goal_slim,
                    "meta": {
                        "scenario_id": scenario_id,
                        "target_scene_id": target["scene_id"],
                        "observed_scene_ids": observed_ids,
                        "user_id": user_id,
                        "env_id": env_id,
                        "mode": mode_name,
                        "seed": args.seed,
                        "gt_total_pairs": total_pairs,
                        "profile_type": target.get("profile_type"),
                    },
                }
                total_variants += 1

        surfaces_by_group[group_key] = sorted(surf_holder)

    if not args.with_errs:
        scenarios = {
            sid: payload
            for sid, payload in scenarios.items()
            if payload["meta"]["mode"] == "empty"
            or payload["meta"]["mode"].endswith("_correct")
        }

    scenarios_path = out_dir / "scenarios.pkl"
    with scenarios_path.open("wb") as f:
        pkl.dump(scenarios, f, protocol=pkl.HIGHEST_PROTOCOL)

    jsonl_path = out_dir / "scenarios.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for sid, payload in scenarios.items():
            record = {"scenario_id": sid, **payload}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    vocab_path = out_dir / "object_vocab.json"
    with vocab_path.open("w", encoding="utf-8") as f:
        json.dump({"objects": object_vocab}, f, ensure_ascii=False, indent=2)

    surfaces_path = out_dir / "env_surfaces.json"
    with surfaces_path.open("w", encoding="utf-8") as f:
        json.dump(surfaces_by_group, f, ensure_ascii=False, indent=2)

    print(f"✅ Groups kept: {n_groups}, skipped (size != {expected_group_size}): {skipped_groups}")
    print(
        f"✅ Variants saved: {len(scenarios)} (raw attempted: {total_variants}, skipped: {skipped_variants})"
    )
    print(f"📦 Scenarios: {scenarios_path}")
    print(f"📄 JSONL: {jsonl_path}")
    print(f"📘 Object vocab: {vocab_path} (total={len(object_vocab)})")
    print(f"📗 Surfaces per group: {surfaces_path}")


if __name__ == "__main__":
    main()
