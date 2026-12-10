from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any


VALID_ROUTES = {"straight", "bypass_left", "bypass_right", "wait"}


@dataclass(frozen=True)
class NavigationProfile:
    profile_name: str = "balanced"
    personal_space_buffer_bands: int = 0
    interaction_space_buffer_bands: int = 1
    social_intrusion_weight: float = 1.0
    vlm_route_preference_weight: float = 0.25
    user_feedback_weight: float = 2.0
    wait_cost: float = 10.0
    preferred_routes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_navigation_profile(path: Path) -> NavigationProfile:
    try:
        contents = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read navigation profile {path}: {error}") from error
    if not isinstance(contents, dict):
        raise ValueError(f"Navigation profile {path} must contain a JSON object")

    allowed = {item.name for item in fields(NavigationProfile)}
    unknown = set(contents) - allowed
    if unknown:
        raise ValueError(
            f"Unknown navigation profile field(s): {', '.join(sorted(unknown))}"
        )
    profile = NavigationProfile(**contents)
    if not isinstance(profile.profile_name, str) or not profile.profile_name.strip():
        raise ValueError("profile_name must be a non-empty string")
    for name in ("personal_space_buffer_bands", "interaction_space_buffer_bands"):
        value = getattr(profile, name)
        if isinstance(value, bool) or not isinstance(value, int) or value not in range(3):
            raise ValueError(f"{name} must be an integer from 0 to 2")
    for name in (
        "social_intrusion_weight",
        "vlm_route_preference_weight",
        "user_feedback_weight",
        "wait_cost",
    ):
        value = getattr(profile, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if profile.wait_cost == 0:
        raise ValueError("wait_cost must be greater than zero")
    if not isinstance(profile.preferred_routes, dict):
        raise ValueError("preferred_routes must be an object")
    if any(not isinstance(route, str) for route in profile.preferred_routes.values()):
        raise ValueError("preferred_routes values must be route names")
    invalid_routes = {route for route in profile.preferred_routes.values() if route not in VALID_ROUTES}
    if invalid_routes:
        raise ValueError(
            f"preferred_routes values must be one of {', '.join(sorted(VALID_ROUTES))}"
        )
    if any(not isinstance(key, str) or not key.strip() for key in profile.preferred_routes):
        raise ValueError("preferred_routes keys must be non-empty strings")
    return profile


def save_navigation_profile(path: Path, profile: NavigationProfile) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(profile.to_dict(), temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
        os.replace(temporary_path, path)
    except OSError:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
