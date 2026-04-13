# preprocess_contextsortlm.py
"""
Preprocess filtered dataset (no folds) into PARSEC-like scenarios for ContextSortLM,
with compact storage:
- env_config stored ONCE per scenario
- observed/partial/goal only carry: scene_id, object_list, placements

Input:
  --dataset <path to filtered_scenes.pkl>    # from make_filtered_dataset.py
      Each item is a dict with keys:
        scene_id, user_id, profile_type, env_id, env_config, object_list, placements

Assumptions:
  - Upstream step already ensured EXACTLY 6 arrangements per (user_id, env_id).
  - If a group != 6, we skip that env.

For each env-group of 6:
  - each of the 6 scenes becomes a target once; the other 5 are "observed_arrangement_list".
  - we generate the following partial variants for each target:
      empty
      partial_gt_placed5_correct
      partial_gt_placed10_correct
      partial_gt_placed15_correct
      partial_gt_missing1_correct
      partial_gt_placed5_err1
      partial_gt_placed10_err2
      partial_gt_placed15_err3

Output (under --out):
  out/
    scenarios.pkl      # dict: scenario_id -> {
                       #   env_config,
                       #   observed_arrangement_list: [{scene_id, object_list, placements}, ...],
                       #   partial: {scene_id, object_list, placements},
                       #   goal:    {scene_id, object_list, placements},
                       #   meta: {..., observed_scene_ids: [...]}
                       # }  (includes partial error modes only if --with_errs)
    scenarios.jsonl    # one scenario per line (same content)
    sets/empty.pkl|jsonl, sets/partial_correct.pkl|jsonl, sets/partial_errors.pkl|jsonl

Usage:
  python preprocess_contextsortlm.py \
    --dataset ./results/filtered/filtered_scenes.pkl \
    --out ./results/contextsortlm/preprocessed \
    --seed 42 \
    --no-with_errs   # optional: drop partial error modes from main scenarios
"""

from pathlib import Path
import argparse
import pickle as pkl
import random
import json
import copy
from typing import Dict, Any, List, Tuple


def load_filtered_pickle(pkl_path: Path) -> List[Dict[str, Any]]:
    with pkl_path.open("rb") as f:
        return pkl.load(f)


def group_by_user_env(scenes: List[Dict[str, Any]]):
    grouped = {}
    for s in scenes:
        key = (s["user_id"], s["env_id"])
        grouped.setdefault(key, []).append(s)
    return grouped


def objects_list(scene: Dict[str, Any]) -> List[str]:
    return [
        o["name"]
        for o in scene.get("object_list", [])
        if isinstance(o, dict) and "name" in o
    ]


def find_unplaced_key(placements: Dict[str, List[str]]) -> str:
    for k in placements.keys():
        if k.startswith("UNPLACED_default_"):
            return k
    return None


def non_unplaced_surfaces(placements: Dict[str, List[str]]) -> List[str]:
    return [k for k in placements.keys() if not k.startswith("UNPLACED_default_")]


# ---------- COMPACT HELPERS (no env_config duplication) ----------


def slim_arr(scene_like: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only scene_id, object_list, placements."""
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


# ---------- PARTIAL BUILDERS (return SLIM dicts) ----------


def make_empty_partial(target: Dict[str, Any]) -> Dict[str, Any]:
    goal_pl = target["placements"]
    partial_pl = {k: [] for k in goal_pl.keys()}
    unplaced = find_unplaced_key(goal_pl)
    if unplaced is None:
        unplaced = "UNPLACED_default_0_unplaced"
        partial_pl[unplaced] = []
    # all objects go into UNPLACED
    all_objs = objects_list(target)
    partial_pl[unplaced] = list(all_objs)
    return slim_from_parts(
        scene_id=f"{target['scene_id']}__partial-empty",
        object_list=target["object_list"],
        placements=partial_pl,
    )


def collect_gt_pairs(goal_pl: Dict[str, List[str]]) -> List[Tuple[str, str]]:
    pairs = []
    for surf, objs in goal_pl.items():
        if surf.startswith("UNPLACED_default_"):
            continue
        for o in objs:
            pairs.append((surf, o))
    return pairs


def make_gt_partial_with_k(
    target: Dict[str, Any], k: int, rng: random.Random
) -> Dict[str, Any] or None:
    goal_pl = target["placements"]
    pairs = collect_gt_pairs(goal_pl)
    if k < 0:
        k = 0
    if k > len(pairs):
        return None

    rng.shuffle(pairs)
    keep = set(pairs[:k])

    partial_pl = {kk: [] for kk in goal_pl.keys()}
    unplaced = find_unplaced_key(goal_pl)
    if unplaced is None:
        unplaced = "UNPLACED_default_0_unplaced"
        partial_pl[unplaced] = []

    kept_objs = set()
    for surf, o in keep:
        partial_pl[surf].append(o)
        kept_objs.add(o)

    # the rest → UNPLACED
    all_objs = objects_list(target)
    for o in all_objs:
        if o not in kept_objs:
            partial_pl[unplaced].append(o)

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
) -> Dict[str, Any] or None:
    goal_pl = target["placements"]
    pairs = collect_gt_pairs(goal_pl)
    total_placed = len(pairs)
    if total_placed < 1:
        return None
    return make_gt_partial_with_k(target, total_placed - 1, rng)


def introduce_errors(
    partial_slim: Dict[str, Any],
    goal_slim: Dict[str, Any],
    errors_n: int,
    rng: random.Random,
) -> Dict[str, Any] or None:
    """
    Move 'errors_n' placed objects to incorrect (non-GT, non-UNPLACED) surfaces.
    partial_slim & goal_slim are SLIM dicts.
    """
    p_pl = partial_slim["placements"]
    g_pl = goal_slim["placements"]

    unplaced = find_unplaced_key(p_pl)
    if unplaced is None:
        return None

    # object -> current surface (only if in non-UNPLACED)
    obj_to_cur = {}
    for surf, objs in p_pl.items():
        if surf.startswith("UNPLACED_default_"):
            continue
        for o in objs:
            obj_to_cur[o] = surf

    if len(obj_to_cur) < errors_n:
        return None

    candidates = list(obj_to_cur.keys())
    rng.shuffle(candidates)
    chosen = candidates[:errors_n]

    wrong_surfaces = non_unplaced_surfaces(p_pl)
    if len(wrong_surfaces) <= 1:
        return None

    gt_obj_to_surf = {}
    for surf, objs in g_pl.items():
        if surf.startswith("UNPLACED_default_"):
            continue
        for o in objs:
            gt_obj_to_surf[o] = surf

    new_pl = copy.deepcopy(p_pl)
    for o in chosen:
        cur_surf = obj_to_cur[o]
        gt_surf = gt_obj_to_surf.get(o, None)
        choices = [s for s in wrong_surfaces if s != gt_surf and s != cur_surf]
        if not choices:
            return None
        new_surf = rng.choice(choices)
        try:
            new_pl[cur_surf].remove(o)
        except ValueError:
            return None
        new_pl[new_surf].append(o)

    return slim_from_parts(
        scene_id=partial_slim["scene_id"] + f"__err{errors_n}",
        object_list=partial_slim["object_list"],
        placements=new_pl,
    )


# ---------- MAIN ----------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Path to filtered_scenes.pkl")
    ap.add_argument(
        "--out",
        required=True,
        help="Output folder for preprocessed scenarios (no folds)",
    )
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument(
        "--with_errs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include partial error scenarios in main scenarios outputs (use --no-with_errs to drop them)",
    )
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load filtered scenes
    scenes = load_filtered_pickle(Path(args.dataset))

    # 2) Group by (user_id, env_id)
    grouped = group_by_user_env(scenes)

    scenarios = {}  # scenario_id -> scenario dict
    n_groups = 0
    n_groups_skipped_size = 0
    n_scenarios_generated = 0
    n_scenarios_skipped = 0

    for (uid, env_id), slist in grouped.items():

        if len(slist) != 6:
            n_groups_skipped_size += 1
            continue

        n_groups += 1
        pool = slist[:]
        rng.shuffle(pool)

        for target in pool:
            others = [s for s in pool if s["scene_id"] != target["scene_id"]]
            if len(others) != 5:
                continue

            # Compact observed (no env_config duplication)
            observed_arrs = [slim_arr(s) for s in others]
            observed_ids = [s["scene_id"] for s in others]

            # Compact goal (slim)
            goal_slim = slim_arr(target)

            # total GT-placed objects (non-unplaced)
            total_pairs = len(collect_gt_pairs(goal_slim["placements"]))

            # variants
            variants = []
            # empty
            variants.append(("empty", make_empty_partial(target)))

            # correct k = 5, 10, 15
            for k in (5, 10, 15):
                part = make_gt_partial_with_k(target, k, rng)
                if part is not None:
                    variants.append((f"partial_gt_placed{k}_correct", part))
                else:
                    n_scenarios_skipped += 1

            # missing1
            miss1 = make_gt_partial_missing_1(target, rng)
            if miss1 is not None:
                variants.append(("partial_gt_missing1_correct", miss1))
            else:
                n_scenarios_skipped += 1

            # error variants from k = (5,1), (10,2), (15,3)
            err_specs = [(5, 1), (10, 2), (15, 3)]
            for k, e in err_specs:
                base = make_gt_partial_with_k(target, k, rng)
                if base is None:
                    n_scenarios_skipped += 1
                    continue
                with_err = introduce_errors(base, goal_slim, e, rng)
                if with_err is None:
                    n_scenarios_skipped += 1
                    continue
                variants.append((f"partial_gt_placed{k}_err{e}", with_err))

            # Emit scenarios (store env_config ONCE)
            for mode_name, partial_slim in variants:
                scenario_id = (
                    f"{target['user_id']}__{target['scene_id']}__mode-{mode_name}"
                )
                env_cfg = copy.deepcopy(target["env_config"])
                env_cfg.pop("object_list", None)

                scenarios[scenario_id] = {
                    "env_config": env_cfg,
                    "observed_arrangement_list": observed_arrs,  # [{scene_id, object_list, placements}]
                    "partial": partial_slim,  # {scene_id, object_list, placements}
                    "goal": goal_slim,  # {scene_id, object_list, placements}
                    "meta": {
                        "scenario_id": scenario_id,
                        "target_scene_id": target["scene_id"],
                        "observed_scene_ids": observed_ids,
                        "user_id": uid,
                        "env_id": env_id,
                        "mode": mode_name,
                        "seed": args.seed,
                        "gt_total_pairs": total_pairs,
                        "profile_type": target["profile_type"],
                    },
                }
                n_scenarios_generated += 1

    if args.with_errs:
        scenarios_to_write = scenarios
        dropped_errs = 0
    else:
        scenarios_to_write = {
            sid: payload
            for sid, payload in scenarios.items()
            if payload["meta"]["mode"] == "empty"
            or payload["meta"]["mode"].endswith("_correct")
        }
        dropped_errs = len(scenarios) - len(scenarios_to_write)

    # 3) Save pickle
    pkl_path = out_dir / "scenarios.pkl"
    with pkl_path.open("wb") as f:
        pkl.dump(scenarios_to_write, f, protocol=pkl.HIGHEST_PROTOCOL)

    # 4) Save JSONL
    jsonl_path = out_dir / "scenarios.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for sid, payload in scenarios_to_write.items():
            rec = {"scenario_id": sid, **payload}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"✅ Environments kept: {n_groups}, skipped (size != 6): {n_groups_skipped_size}"
    )
    print(
        f"✅ Scenarios generated: {n_scenarios_generated}  (skipped variants: {n_scenarios_skipped})"
    )
    if not args.with_errs:
        print(
            f"❌ Excluded scenarios with artificial errors: {dropped_errs} scenarios ignored (--with_errs={args.with_errs})"
        )
    print(f"✅ Scenarios written: {len(scenarios_to_write)}")
    print(f"📦 {pkl_path}")
    print(f"📄 {jsonl_path}")

    # ---------- Sets ----------
    sets = {
        "empty": {},
        "partial_correct": {},
        "partial_errors": {},
    }
    for sid, payload in scenarios.items():
        mode = payload["meta"]["mode"]
        if mode == "empty":
            sets["empty"][sid] = payload
        elif mode.endswith("_correct"):
            sets["partial_correct"][sid] = payload
        elif "_err" in mode:
            sets["partial_errors"][sid] = payload

    sets_dir = out_dir / "sets"
    sets_dir.mkdir(parents=True, exist_ok=True)

    for name, subset in sets.items():
        spkl = sets_dir / f"{name}.pkl"
        with spkl.open("wb") as f:
            pkl.dump(subset, f, protocol=pkl.HIGHEST_PROTOCOL)

        sjsonl = sets_dir / f"{name}.jsonl"
        with sjsonl.open("w", encoding="utf-8") as f:
            for sid, payload in subset.items():
                rec = {"scenario_id": sid, **payload}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"📦 Sets written under {sets_dir}:")
    for name, subset in sets.items():
        print(f"   - {name}: {len(subset)} scenarios")


if __name__ == "__main__":
    main()
