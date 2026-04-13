"""Report non-null placement counts per environment for each profile JSON."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple


def collect_stats(json_path: Path) -> Dict[str, Tuple[int, int]]:
    """Return {env_id: (non_null_count, total_attempts)} for a JSON profile."""
    with json_path.open("r", encoding="utf-8") as f:
        profile = json.load(f)

    stats: Dict[str, Tuple[int, int]] = defaultdict(lambda: [0, 0])  # type: ignore[assignment]
    for arrangement in profile.get("arrangements", []):
        env_id = arrangement.get("env_id")
        if not env_id:
            continue
        counts = stats[env_id]
        counts[1] += 1  # total attempts
        if arrangement.get("placements") is not None:
            counts[0] += 1  # non-null placements
    return {env_id: (counts[0], counts[1]) for env_id, counts in stats.items()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check how many non-null placements exist per environment in profile JSON files."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default="/Users/samco/Local/LLMProfiler/LLMProfiler/data/006_gpt-4o_placements_09_09",
        help="Directory containing profile JSON files.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=6,
        help="Minimum number of non-null placements required to report OK (default: 6).",
    )
    args = parser.parse_args()

    data_dir = args.data_dir
    if not data_dir.is_dir():
        raise SystemExit(f"Directory not found: {data_dir}")

    json_files = sorted(data_dir.glob("*.json"))
    if not json_files:
        raise SystemExit(f"No JSON files found in {data_dir}")

    contain_ko_profiles = []
    for json_path in json_files:
        stats = collect_stats(json_path)
        user_id = json_path.stem
        print(f"Profil {user_id}")
        if not stats:
            print("  (aucun environnement trouvé)")
            continue
        for env_id, (non_null, total) in sorted(stats.items()):
            status = "OK" if non_null >= args.threshold else "KO"
            if status == "KO":
                (
                    contain_ko_profiles.append(user_id)
                    if user_id not in contain_ko_profiles
                    else None
                )
            print(f"  - {env_id}: {status} ({non_null}/{total} essais non nuls)")

    if len(contain_ko_profiles) == 0:
        print("[VALID] Enough arrangement for each environment of each profile.")
    else:
        print(
            f"[INVALID] {len(contain_ko_profiles)} profile(s) have missing arrangement(s):\n  - {contain_ko_profiles}"
        )


if __name__ == "__main__":
    main()
