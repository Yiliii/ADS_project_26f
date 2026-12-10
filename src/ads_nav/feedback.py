from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from ads_nav.profile import (
    VALID_ROUTES,
    load_navigation_profile,
    save_navigation_profile,
)


def record_route_feedback(
    prediction_file: Path,
    row_index: int,
    preferred_route: str,
    profile_path: Path,
    feedback_log: Path,
) -> dict[str, Any]:
    if preferred_route not in VALID_ROUTES:
        raise ValueError(f"Unknown route {preferred_route!r}")
    if row_index < 0:
        raise ValueError("--row-index must be non-negative")
    resolved_paths = {
        prediction_file.resolve(),
        profile_path.resolve(),
        feedback_log.resolve(),
    }
    if len(resolved_paths) != 3:
        raise ValueError("prediction, profile, and feedback-log paths must be different files")
    record = find_prediction_record(prediction_file, row_index)
    ground_truth = record.get("ground_truth")
    if not isinstance(ground_truth, dict):
        raise ValueError("Selected prediction record has no original SNEI ground_truth object")
    interaction_type = ground_truth.get("Interaction_Type")
    context = ground_truth.get("Context")
    context = context if isinstance(context, dict) else {}
    crowd_density = context.get("Crowd Density")
    context_key = _context_key(interaction_type, crowd_density)
    prediction = record.get("prediction")
    predicted_route = prediction.get("route_choice") if isinstance(prediction, dict) else None
    if predicted_route not in VALID_ROUTES:
        raise ValueError("Selected prediction record has no valid prediction.route_choice")
    grounding = record.get("grounding")
    if not isinstance(grounding, dict):
        raise ValueError("Selected prediction record has no grounding object")
    requirements = grounding.get("requirements")
    if not isinstance(requirements, list):
        raise ValueError("Selected prediction grounding has no requirements array")
    profile = load_navigation_profile(profile_path)
    updated_routes = dict(profile.preferred_routes)
    updated_routes[context_key] = preferred_route
    updated_profile = replace(profile, preferred_routes=updated_routes)
    save_navigation_profile(profile_path, updated_profile)

    feedback = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "feedback_type": "preferred_route",
        "sample_id": record.get("sample_id"),
        "row_index": row_index,
        "dataset_id": (record.get("dataset") or {}).get("id"),
        "dataset_config": (record.get("dataset") or {}).get("config"),
        "method": (prediction or {}).get("method") if isinstance(prediction, dict) else None,
        "previous_route": predicted_route,
        "preferred_route": preferred_route,
        "context_key": context_key,
        "profile_name": updated_profile.profile_name,
        "profile_path": str(profile_path.resolve()),
        "previous_context_preference": profile.preferred_routes.get(context_key),
        "updated_context_preference": preferred_route,
        "profile_before": profile.to_dict(),
        "profile_after": updated_profile.to_dict(),
        "future_application": (
            "Risk-aware planning applies the profile's user_feedback_weight as an "
            "additional cost to other eligible routes; it does not train the VLM "
            "or guarantee higher SNEI action-label agreement."
        ),
        "grounded_requirement_ids": [
            item.get("requirement_id")
            for item in requirements
            if isinstance(item, dict)
        ],
    }
    feedback_log.parent.mkdir(parents=True, exist_ok=True)
    with feedback_log.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(feedback, ensure_ascii=False) + "\n")
    return {
        "feedback": feedback,
        "profile": updated_profile.to_dict(),
        "feedback_log": str(feedback_log.resolve()),
    }


def find_prediction_record(path: Path, row_index: int) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    with path.open(encoding="utf-8") as prediction_file:
        for line_number, line in enumerate(prediction_file, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid prediction JSON at {path}:{line_number}") from error
            dataset = record.get("dataset") if isinstance(record, dict) else None
            if isinstance(dataset, dict) and dataset.get("row_index") == row_index:
                return record
    raise ValueError(f"No prediction for row index {row_index} in {path}")


def _context_key(interaction_type: object, crowd_density: object) -> str:
    interaction = " ".join(interaction_type.lower().split()) if isinstance(interaction_type, str) else ""
    density = " ".join(crowd_density.lower().split()) if isinstance(crowd_density, str) else ""
    return f"{interaction}|{density}"
