import random
import hashlib
from typing import Dict, List, Any, Optional


def generate_environment_config(
    room: str,
    env_id: str,
    furniture_data: Dict[str, Any],
    env_seed,
    attempt_limit: int = 500,
) -> Dict[str, Any]:
    """
    Generate a random environment configuration for a given room.

    All starred args (*) are hyperparameters that you can override from generate_dataset.py.
    """

    from rules.envs_rules import (
        REQUIRED_BY_ROOM,
        ROOM_FURNITURE_LIMITS,
        MIN_FURNITURE,
        MAX_DUPLICATE_PER_FURNITURE,
    )
    from collections import Counter

    rng = random.Random(env_seed)

    furniture_list = [
        (name, list(info["variations"].keys()))
        for name, info in furniture_data.items()
        if name != "UNPLACED" and room in info.get("room", [])
    ]

    # The max # of furniture depends on the room and is defined in the envs rules
    max_furniture_allowed = ROOM_FURNITURE_LIMITS.get(room, MIN_FURNITURE)
    # Mandatory furniture(s) for a specific room like a bed in a room
    required = REQUIRED_BY_ROOM.get(room, [])

    for _ in range(attempt_limit):
        k = rng.randint(MIN_FURNITURE, max_furniture_allowed)
        combo = rng.choices(furniture_list, k=k)
        names = [name for name, _ in combo]

        # Check 1 : required objects
        if room == "Bathroom":
            present_count = sum(req in names for req in required)
            if (
                present_count != 1
            ):  # Needs to be exactly one for bathroom as we won't support envs w/ a shower AND a bathub
                continue
        elif required and not any(req in names for req in required):
            continue

        # Check 2 : authorized multiplicity
        counts = Counter(names)
        if any(
            (count > 1 and not furniture_data[name].get("allow_multiple", False))
            or (count > MAX_DUPLICATE_PER_FURNITURE)
            for name, count in counts.items()
        ):
            continue

        # If we reach here, combination is kept
        furniture_entries: List[Dict[str, Any]] = []
        for name, variations in combo:
            variation = rng.choice(variations)
            v_info = furniture_data[name]["variations"][variation]
            furniture_entries.append(
                {
                    "name": name,
                    "variation": variation,
                    "description": v_info.get("description", ""),
                    "surfaces": v_info["surfaces"],
                }
            )

        # Add UNPLACED
        unplaced_data = furniture_data["UNPLACED"]
        variation = "default"
        surfaces = unplaced_data["variations"][variation]["surfaces"]
        description = unplaced_data["variations"][variation].get("description", "")
        furniture_entries.append(
            {
                "name": "UNPLACED",
                "variation": variation,
                "surfaces": surfaces,
                "description": description,
            }
        )

        norm_complexity_score = compute_normalized_complexity(
            furniture_entries, furniture_data
        )

        return {
            "env_id": env_id,
            "room": room,
            "furniture": furniture_entries,
            "norm_complexity_score": norm_complexity_score,
        }

    raise RuntimeError(f"Could not generate a valid environment for room: {room}")


def compute_normalized_complexity(
    furniture_entries: List[Dict[str, Any]], furniture_data: Dict[str, Any]
) -> float:
    """
    Compute a 0..1 normalized complexity score across chosen variations per furniture.
    """
    from rules.envs_rules import VARIATION_SCORES

    scores = []
    for item in furniture_entries:
        name = item["name"]
        variation = item["variation"]
        if name == "UNPLACED":
            continue
        max_var = max(
            furniture_data[name]["variations"].keys(),
            key=lambda v: VARIATION_SCORES.get(v, 0),
        )
        max_score = VARIATION_SCORES.get(max_var, 1)
        actual_score = VARIATION_SCORES.get(variation, 1)
        scores.append(actual_score / max_score)
    return round(sum(scores) / len(scores), 3) if scores else 0.0


def seed_from_string(s: str) -> int:
    """Hash a string to a deterministic integer seed."""
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)
