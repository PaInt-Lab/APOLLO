import random
import os
import json
from typing import List
from data_structure import Arrangement, UserProfile
from environment_utils import generate_environment_config, seed_from_string
import pprint
from collections import defaultdict

from arrangement_utils import generate_object_pool, generate_placements


def generate_user_arrangements(
    user_id: str,
    profile_type: str,
    furniture_data: dict,
    object_data: dict,
    profiles_data: dict,
    num_envs: int = 1,
    arrangements_per_env: int = 1,
    environment_types: List[str] = None,
    object_pool_size: int = 20,
    object_pool_mode: str = "mixed",
    llm_model: str = "gemma3:27b",
    base_seed: int = 42,
) -> UserProfile:
    """
    Generates a full user profile with several arrangements across one or more environments.
    """
    user_seed = base_seed + seed_from_string(user_id)
    user = UserProfile(
        user_id=user_id, profile_type=profile_type
    )  # Create a user instance w/ an ID and a type

    # print("User Characteristics:")
    # print(user.user_id, user.profile_type, user.arrangements)

    # If the types of environments aren't precised, create for all
    if environment_types is None:
        environment_types = ["Kitchen", "Bedroom", "Bathroom", "LivingRoom", "Office"]

    room_counts = defaultdict(int)

    # Generate the env on the fly
    arr_counter = 0
    for env_idx in range(num_envs):  # For each different envs we want for the user
        env_type = environment_types[env_idx % len(environment_types)]  # One of each
        ridx = room_counts[env_type]  # per-room counter
        env_id = f"{env_type.lower()}_env_{ridx:04d}"
        room_counts[env_type] += 1

        env_seed = user_seed + seed_from_string(env_id)
        env_config = generate_environment_config(
            env_type, env_id, furniture_data, env_seed
        )

        # print("Env Config:")
        # pprint.pprint(env_config)
        # print("\n\n\n\n")

        # Repeat for the # of arrangements we want per env (different object pool)
        for a_idx in range(arrangements_per_env):

            arrangement_id = f"{env_id}_arr_{a_idx:02d}"
            arr_seed = env_seed + seed_from_string(arrangement_id)

            arr_counter += 1
            print(
                f" -> [{arr_counter}/{int(num_envs*arrangements_per_env)}] Generating {user_id}_{arrangement_id}..."
            )

            # Sample the object pool
            object_list = generate_object_pool(
                room=env_type,
                object_catalog=object_data,
                object_pool_size=object_pool_size,
                mode=object_pool_mode,  # or "random", "room_only"
                seed=arr_seed,
            )

            # # We want to test that the pool rules are correct.
            # print([(elem["name"], elem["room_hint"]) for elem in object_list])
            # print(len(object_list))

            # we're using all the arrangements for this env
            history = [
                {"arrangement_id": arr.arrangement_id, "placements": arr.placements}
                for arr in user.arrangements
                if arr.env_id == env_id
            ]
            # pprint.pprint(object_list)
            # print("\n\n\n\n")

            # Generate the placement
            placements = generate_placements(
                env_config=env_config,
                object_list=object_list,
                profile_type=profile_type,
                furniture_data=furniture_data,
                profiles_data=profiles_data,
                prev_arrangements=history,
                model=llm_model,
            )
            # print("\n\n\n\n")
            # print(placements)
            # print("\n\n\n\n")

            # Define it as an arrangement instance
            arrangement = Arrangement(
                arrangement_id=arrangement_id,
                env_id=env_id,
                env_config=env_config,
                object_list=object_list,
                placements=placements,
            )
            # print("Arrangement Obj:")
            # pprint.pprint(arrangement.to_dict())
            # print("\n\n\n\n")

            # Add this arrangement to the current user instance
            user.add_arrangement(arrangement)

    # print("Final User:")
    # pprint.pprint(user.to_dict())

    return user


if __name__ == "__main__":

    furniture_path = "../data/furnitures/furnitures.json"
    with open(furniture_path) as f:
        furniture_data_full = json.load(f)
        furniture_data = furniture_data_full.get("furniture", furniture_data_full)

    object_path = "../data/objects/objects.json"
    with open(object_path) as f:
        object_data_full = json.load(f)
        object_data = object_data_full.get("objects", object_data_full)

    profile = generate_user_arrangements(
        user_id="user_001",
        profile_type="Visual Curator",
        furniture_data=furniture_data,
        object_data=object_data,
        num_envs=1,
        arrangements_per_env=2,
        environment_types=["Kitchen", "Bedroom"],
    )
    # os.makedirs("../data/users", exist_ok=True)
    # profile.to_json("../data/users/user_001.json")
