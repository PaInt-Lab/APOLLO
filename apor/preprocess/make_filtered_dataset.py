# make_filtered_dataset.py
"""
Create a model-agnostic filtered dataset from raw per-user JSON files.

Example:
  python make_filtered_dataset.py \
    --raw ./data/raw_json \
    --out ./data/filtered/bee_5arr \
    --profiles Bee \
    --num_arr 5 \
    --seed 42 \
    --shard_by user \
    --write_pickle
"""

import argparse
import json
import random
from pathlib import Path
import pickle as pkl
from typing import Dict, Any, List


def load_raw_users(raw_dir: Path) -> List[Dict[str, Any]]:
    users = []
    for fp in sorted(raw_dir.glob("*.json")):
        with fp.open("r") as f:
            users.append(json.load(f))
    return users


# Minimal verif: A bigcompleteger check of the arrangement integrity might
# be done here. However it might be better to do it while generation and
# assume that the syntax and placements are perfect here.
def _is_valid_arr(arr):
    p = arr.get("placements")
    if not isinstance(p, dict):
        return False

    # Minimum verification: each key is a str and each value is a list of str
    for k, v in p.items():
        if not isinstance(k, str):
            return False
        if not isinstance(v, list):
            return False
        for o in v:
            if not isinstance(o, str):
                return False

    return True


def iter_filtered_scenes(
    users: List[Dict[str, Any]],
    profiles: List[str],
    include_users: List[str],
    exclude_users: List[str],
    num_arr: int,
    seed: int,
) -> List[Dict[str, Any]]:
    rnd = random.Random(seed)
    scenes = []
    n_user_filtered = 0

    for user in users:
        uid = user.get("user_id")
        ptype = user.get("profile_type")

        if include_users and uid not in include_users:
            continue
        if exclude_users and uid in exclude_users:
            continue
        if profiles and ptype not in profiles:
            continue

        n_user_filtered += 1

        raw_arrs = user.get("arrangements", [])
        valid_arrs = [a for a in raw_arrs if _is_valid_arr(a)]

        # Groupe par env_id
        env2arrs: Dict[str, List[Dict[str, Any]]] = {}
        for a in valid_arrs:
            env2arrs.setdefault(a["env_id"], []).append(a)

        for env_id, arr_list in env2arrs.items():
            if len(arr_list) < num_arr:
                print(
                    f"⚠️ Skipping env {env_id} for user {uid}: only {len(arr_list)} arrangements, need {num_arr}."
                )
                continue

            labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

            arrs = arr_list[:]
            rnd.shuffle(arrs)
            arrs = arrs[:num_arr]

            for idx, arr in enumerate(arrs):
                # lettre pour ce slot
                suffix = labels[idx] if idx < len(labels) else str(idx)

                # si arrangement_id existe déjà et ressemble à "..._arr_<n>", on le remplace
                arr_id = arr.get("arrangement_id")
                if arr_id and "_arr_" in arr_id:
                    base = arr_id.split("_arr_")[0]
                    scene_id = f"{base}_arr_{suffix}"
                else:
                    # fallback
                    scene_id = f"{uid}_{arr.get('env_id','env')}_arr_{suffix}"

                scene = {
                    "scene_id": scene_id,
                    "user_id": uid,
                    "profile_type": ptype,
                    "env_id": arr.get("env_id"),
                    "env_config": arr.get("env_config"),
                    "object_list": arr.get("object_list", []),
                    "placements": arr.get("placements", {}),
                }
                scenes.append(scene)

    return scenes, n_user_filtered


def write_jsonl(path: Path, records: List[Dict[str, Any]]):
    with path.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_shards_by_user(out_dir: Path, scenes: List[Dict[str, Any]]):
    per_user: Dict[str, List[Dict[str, Any]]] = {}
    for s in scenes:
        per_user.setdefault(s["user_id"], []).append(s)
    shard_root = out_dir / "shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    for uid, lst in per_user.items():
        write_jsonl(shard_root / f"{uid}.jsonl", lst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="Folder with raw per-user JSON files")
    ap.add_argument("--out", required=True, help="Output folder for filtered dataset")
    ap.add_argument(
        "--profiles",
        nargs="*",
        default=[],
        help="Profile types to keep (e.g., Bee Cat)",
    )
    ap.add_argument(
        "--include_users", nargs="*", default=[], help="Explicit user_ids to include"
    )
    ap.add_argument(
        "--exclude_users", nargs="*", default=[], help="Explicit user_ids to exclude"
    )
    ap.add_argument(
        "--num_arr",
        type=int,
        default=-1,
        help="Exact number of arrangements per env per user (envs with fewer are skipped).",
    )
    ap.add_argument(
        "--seed", type=int, default=42, help="Seed for deterministic selection"
    )
    ap.add_argument(
        "--shard_by",
        choices=["none", "user"],
        default="none",
        help="Optional sharding mode",
    )
    ap.add_argument(
        "--write_pickle",
        action="store_true",
        help="Also emit a Python pickle list for fast loading",
    )
    args = ap.parse_args()

    raw_dir = Path(args.raw)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.profiles:
        print("No profiles specified: keeping ALL profiles.")
    if not args.include_users:
        print("No include_users specified: keeping ALL users of a certain profile.")
    if not args.exclude_users:
        print(
            "No exclude_users specified: not excluding any user of a certain profile."
        )

    users = load_raw_users(raw_dir)
    scenes, n_user_filtered = iter_filtered_scenes(
        users,
        profiles=args.profiles,
        include_users=args.include_users,
        exclude_users=args.exclude_users,
        num_arr=args.num_arr if args.num_arr >= 0 else None,
        seed=args.seed,
    )

    jsonl_path = out_dir / "filtered_scenes.jsonl"
    write_jsonl(jsonl_path, scenes)

    if args.shard_by == "user":
        write_shards_by_user(out_dir, scenes)

    if args.write_pickle:
        with (out_dir / "filtered_scenes.pkl").open("wb") as f:
            pkl.dump(scenes, f, protocol=pkl.HIGHEST_PROTOCOL)

    meta = {
        "raw_dir": str(raw_dir),
        "out_dir": str(out_dir),
        "num_users_raw": len(users),
        "num_users_filtered": n_user_filtered,
        "num_scenes": len(scenes),
        "profiles": args.profiles,
        "include_users": args.include_users,
        "exclude_users": args.exclude_users,
        "num_arr": args.num_arr,
        "seed": args.seed,
        "shard_by": args.shard_by,
        "artifacts": {
            "jsonl": str(jsonl_path),
            "pickle": (
                str(out_dir / "filtered_scenes.pkl") if args.write_pickle else None
            ),
            "shards_dir": str(out_dir / "shards") if args.shard_by == "user" else None,
        },
    }
    with (out_dir / "meta.json").open("w") as f:
        json.dump(meta, f, indent=2)

    print(f"✅ Wrote {len(scenes)} scenes to {jsonl_path}")
    print(f"📝 Meta: {out_dir / 'meta.json'}")
    if args.shard_by == "user":
        print(f"🧩 Shards in: {out_dir / 'shards'}")
    if args.write_pickle:
        print(f"⚡ Pickle: {out_dir / 'filtered_scenes.pkl'}")


if __name__ == "__main__":
    main()
