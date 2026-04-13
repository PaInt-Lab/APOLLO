import json
from typing import List, Dict, Any, Optional


class Arrangement:
    """Represents a single environment arrangement with object placements."""

    def __init__(
        self,
        arrangement_id: str,
        env_id: str,
        env_config: Dict,
        object_list: List[Dict],
        placements: Dict[str, List[str]],  # surface -> list of object names
    ) -> None:
        """
        Initialize an arrangement.

        :param arrangement_id: Unique identifier for this arrangement.
        :param env_id: Identifier of the environment.
        :param env_config: Environment configuration as a dictionary.
        :param object_list: List of object dictionaries with metadata.
        :param placements: Mapping from surface IDs to lists of object names.
        """
        self.arrangement_id = arrangement_id
        self.env_id = env_id
        self.env_config = env_config
        self.object_list = object_list
        self.placements = placements

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the arrangement to a dictionary.

        :return: Dictionary representation of the arrangement.
        """
        return {
            "arrangement_id": self.arrangement_id,
            "env_id": self.env_id,
            "env_config": self.env_config,
            "object_list": self.object_list,
            "placements": self.placements,
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "Arrangement":
        """
        Create an Arrangement instance from a dictionary.

        :param data: Dictionary with arrangement data.
        :return: Arrangement instance.
        """
        return Arrangement(
            arrangement_id=data["arrangement_id"],
            env_id=data["env_id"],
            env_config=data["env_config"],
            object_list=data["object_list"],
            placements=data["placements"],
        )

    def __repr__(self) -> str:
        return f"Arrangement(id={self.arrangement_id!r}, env={self.env_id!r}, objs={len(self.object_list)})"


class UserProfile:
    """Represents a user profile with associated arrangements."""

    def __init__(
        self,
        user_id: str,
        profile_type: str,
        arrangements: Optional[List[Arrangement]] = None,
    ) -> None:
        """
        Initialize a user profile.

        :param user_id: Unique identifier for the user.
        :param profile_type: Type of profile (e.g., organizational style).
        :param arrangements: Optional list of Arrangement instances.
        """
        self.user_id = user_id
        self.profile_type = profile_type
        self.arrangements = arrangements if arrangements is not None else []

    def add_arrangement(self, arrangement: Arrangement) -> None:
        """
        Add a new arrangement to the profile.

        :param arrangement: Arrangement instance to add.
        """
        self.arrangements.append(arrangement)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the user profile to a dictionary.

        :return: Dictionary representation of the user profile.
        """
        return {
            "user_id": self.user_id,
            "profile_type": self.profile_type,
            "arrangements": [a.to_dict() for a in self.arrangements],
        }

    def to_json(self, path: str) -> None:
        """
        Save the user profile as a JSON file.

        :param path: File path to save the JSON data.
        """
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @staticmethod
    def from_json(path: str) -> "UserProfile":
        """
        Load a user profile from a JSON file.

        :param path: File path to the JSON data.
        :return: UserProfile instance.
        """
        with open(path, "r") as f:
            data = json.load(f)
        arrangements = [Arrangement.from_dict(a) for a in data["arrangements"]]
        return UserProfile(
            user_id=data["user_id"],
            profile_type=data["profile_type"],
            arrangements=arrangements,
        )

    def __repr__(self) -> str:
        return f"UserProfile(id={self.user_id!r}, type={self.profile_type!r}, arrangements={len(self.arrangements)})"
