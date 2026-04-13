import os
import json
from typing import List
from pathlib import Path
import re

from generate_user import generate_user_arrangements
from data_structure import UserProfile


# Loading catalogues
def load_catalog(path: str, key: str) -> dict:
    """
    Load a JSON catalog file and return its contents.
    If a key is provided, return data[key] if it exists, else return the whole JSON.
    """
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get(key, data)


# === Load Profiles ===
def load_profiles(data_dir: Path) -> dict:
    """
    Load the profiles JSON from the data directory.

    Args:
        data_dir: Path to the root "data" directory.

    Returns:
        The raw profiles dictionary as loaded from JSON.
    """
    profile_path = data_dir / "profiles" / "final_profiles.json"
    with profile_path.open("r", encoding="utf-8") as f:
        return json.load(f)


# Clean saving of a user
def save_user_profile(user: UserProfile, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{user.user_id}.json")
    user.to_json(path)


def slugify_profile_type(profile_type: str) -> str:
    s = profile_type.strip().lower().replace(" ", "_")
    return re.sub(r"[^a-z0-9_]+", "", s)


def next_user_index(output_dir: Path, profile_slug: str) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    max_idx = -1
    for p in output_dir.glob(f"{profile_slug}_*.json"):
        try:
            idx = int(p.stem.split("_")[-1])
            max_idx = max(max_idx, idx)
        except ValueError:
            pass
    return max_idx + 1


def _get_env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    return Path(raw) if raw else default


def _get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return default if raw is None else int(raw)


def _get_env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    return default if raw is None else raw


def _get_env_list(name: str, default, allow_none: bool = False):
    raw = os.getenv(name)
    if raw is None:
        return default

    raw_stripped = raw.strip()
    if allow_none and raw_stripped.lower() in {"", "none", "null"}:
        return None

    try:
        parsed = json.loads(raw_stripped)
    except json.JSONDecodeError:
        items = [part.strip() for part in raw_stripped.split(",") if part.strip()]
        if not items and allow_none:
            return None
        return items or default

    if parsed is None and allow_none:
        return None

    return parsed if isinstance(parsed, list) else default


def build_dataset(
    data_dir: Path,
    output_dir: Path,
    profile_types: List[str],
    num_users_per_type: int,
    num_envs: int,
    arrangements_per_env: int,
    environment_types: List[str],
    object_pool_size: int = 20,
    object_pool_mode: str = "mixed",
    llm_model: str = "gemma3:27b",
    base_seed: int = 42,
):
    furniture_data = load_catalog(
        data_dir / "furnitures" / "furnitures.json", "furniture"
    )
    object_data = load_catalog(data_dir / "objects" / "objects.json", "objects")

    all_profiles = load_profiles(data_dir)
    # Retrieve all profiles
    if profile_types is None:
        profiles_data = all_profiles
        profile_types = [profiles_data[p]["name"] for p in profiles_data]

    # Retrieve all the wanted profiles
    else:
        profiles_data = {p: all_profiles[p] for p in profile_types if p in all_profiles}

    for profile_type in profile_types:
        slug = slugify_profile_type(profile_type)
        start_idx = next_user_index(output_dir, slug)
        for user_idx in range(start_idx, start_idx + num_users_per_type):
            user_id = f"{slug}_{user_idx:04d}"

            print(f"Generating {user_id}...")
            user = generate_user_arrangements(
                user_id=user_id,
                profile_type=profile_type,
                furniture_data=furniture_data,
                object_data=object_data,
                profiles_data=profiles_data,
                num_envs=num_envs,
                arrangements_per_env=arrangements_per_env,
                environment_types=environment_types,
                object_pool_size=object_pool_size,
                object_pool_mode=object_pool_mode,
                llm_model=llm_model,
                base_seed=base_seed,
            )
            save_user_profile(user, output_dir)


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / "data"

    # Default global settings (overridable via env vars)
    DEFAULT_OUTPUT_DIR = DATA_DIR / "007_gemma-27b_placements_25_10"
    DEFAULT_PROFILE_TYPES = ["Thematic"]  # All
    DEFAULT_NUM_USERS_PER_TYPE = 3
    DEFAULT_NUM_ENVS = 5
    DEFAULT_ARRANGEMENTS_PER_ENV = 10
    DEFAULT_ENVIRONMENT_TYPES = None  # All 5
    DEFAULT_OBJECT_POOL_SIZE = 20
    DEFAULT_OBJECT_POOL_MODE = "mixed"
    DEFAULT_LLM_MODEL = "openai:gpt-4o"

    OUTPUT_DIR = _get_env_path("GENERATE_DATASET_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)
    PROFILE_TYPES = _get_env_list(
        "GENERATE_DATASET_PROFILE_TYPES", DEFAULT_PROFILE_TYPES
    )
    NUM_USERS_PER_TYPE = _get_env_int(
        "GENERATE_DATASET_NUM_USERS_PER_TYPE", DEFAULT_NUM_USERS_PER_TYPE
    )
    NUM_ENVS = _get_env_int("GENERATE_DATASET_NUM_ENVS", DEFAULT_NUM_ENVS)
    ARRANGEMENTS_PER_ENV = _get_env_int(
        "GENERATE_DATASET_ARRANGEMENTS_PER_ENV", DEFAULT_ARRANGEMENTS_PER_ENV
    )
    ENVIRONMENT_TYPES = _get_env_list(
        "GENERATE_DATASET_ENVIRONMENT_TYPES",
        DEFAULT_ENVIRONMENT_TYPES,
        allow_none=True,
    )
    OBJECT_POOL_SIZE = _get_env_int(
        "GENERATE_DATASET_OBJECT_POOL_SIZE", DEFAULT_OBJECT_POOL_SIZE
    )
    OBJECT_POOL_MODE = _get_env_str(
        "GENERATE_DATASET_OBJECT_POOL_MODE", DEFAULT_OBJECT_POOL_MODE
    )
    LLM_MODEL = _get_env_str("LLM_MODEL", DEFAULT_LLM_MODEL)

    build_dataset(
        data_dir=DATA_DIR,
        output_dir=OUTPUT_DIR,
        profile_types=PROFILE_TYPES,
        num_users_per_type=NUM_USERS_PER_TYPE,
        num_envs=NUM_ENVS,
        arrangements_per_env=ARRANGEMENTS_PER_ENV,
        environment_types=ENVIRONMENT_TYPES,
        object_pool_size=OBJECT_POOL_SIZE,
        object_pool_mode=OBJECT_POOL_MODE,
        llm_model=LLM_MODEL,
    )
