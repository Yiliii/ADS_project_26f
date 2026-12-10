from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from ads_nav import __version__
from ads_nav.dataset import DATASET_ID, get_snei_image, parse_scene
from ads_nav.feedback import find_prediction_record
from ads_nav.grounding import (
    DEFAULT_REQUIREMENT_LIBRARY,
    describe_relative_grounding,
    infer_requirements,
    load_requirement_library,
)
from ads_nav.planning import (
    choose_risk_aware_path,
    default_paths,
    score_risk_aware_paths,
)
from ads_nav.profile import (
    NavigationProfile,
    VALID_ROUTES,
    load_navigation_profile,
    save_navigation_profile,
)
from ads_nav.vision import (
    MODEL_REVISION,
    PERSONALIZATION_PROMPT_VERSION,
    LocalSocialNavigationVLM,
    ModelOutputError,
    parse_prediction,
)

DEFAULT_TRACE_FILE = (
    Path(__file__).resolve().parents[2] / "data" / "personalization_traces.jsonl"
)

_ROUTE_TERMS = {
    "straight": "straight",
    "forward": "straight",
    "ahead": "straight",
    "center": "straight",
    "centre": "straight",
    "left": "bypass_left",
    "right": "bypass_right",
    "wait": "wait",
    "stop": "wait",
}
_ROUTE_PREFERENCE = re.compile(
    r"\b(?:prefer(?:red)?|rather|favor|favour|choose|select|want|would like)\s+"
    r"(?:(?:to)\s+)?"
    r"(?:(?:go(?:ing)?|mov(?:e|ing)|tak(?:e|ing)|pass(?:ing)?|"
    r"stay(?:ing)?|keep(?:ing)?|walk(?:ing)?)\s+)?"
    r"(?:(?:to|on)\s+)?(?:the\s+)?"
    r"(straight|forward|ahead|center|centre|bypass_left|left|bypass_right|right|wait|stop)\b"
)


def personalize_saved_scene(
    prediction_file: Path,
    row_index: int,
    instruction: str,
    profile_path: Path,
    trace_file: Path,
    requirement_library: Path | None = None,
    mode: str = "deterministic",
    parquet_path: Path | None = None,
    model_path: Path | None = None,
    model_revision: str = MODEL_REVISION,
    offline: bool = False,
    _record: dict[str, Any] | None = None,
    _vlm_source_record: dict[str, Any] | None = None,
    _vlm_source_file: Path | None = None,
    _planning_preference_route: str | None = None,
    _image_bytes: bytes | None = None,
    _vlm_runner: LocalSocialNavigationVLM | None = None,
    _save_profile: bool = True,
) -> dict[str, Any]:
    if row_index < 0:
        raise ValueError("--row-index must be non-negative")
    if not instruction.strip():
        raise ValueError("--instruction must not be empty")
    if mode not in {"deterministic", "vlm"}:
        raise ValueError("mode must be 'deterministic' or 'vlm'")
    if (
        _planning_preference_route is not None
        and _planning_preference_route not in VALID_ROUTES
    ):
        raise ValueError(
            f"Unsupported planner preference route: {_planning_preference_route!r}"
        )

    resolved_paths = {
        prediction_file.resolve(),
        profile_path.resolve(),
        trace_file.resolve(),
    }
    if len(resolved_paths) != 3:
        raise ValueError("prediction, profile, and trace paths must be different files")

    record = (
        _record
        if _record is not None
        else find_prediction_record(prediction_file, row_index)
    )
    ground_truth = record.get("ground_truth")
    if not isinstance(ground_truth, dict):
        raise ValueError("Selected prediction record has no original SNEI ground_truth object")
    prediction = record.get("prediction")
    vlm_source_record = _vlm_source_record or record
    if _vlm_source_record is not None:
        vlm_dataset = vlm_source_record.get("dataset")
        if not isinstance(vlm_dataset, dict) or vlm_dataset.get("row_index") != row_index:
            raise ValueError(f"VLM context record does not match row index {row_index}")
        if vlm_source_record.get("ground_truth") != ground_truth:
            raise ValueError(
                f"VLM context annotation does not match baseline row {row_index}"
            )
    vlm_source_prediction = vlm_source_record.get("prediction")
    vision_model = (
        vlm_source_prediction.get("vision_model")
        if isinstance(vlm_source_prediction, dict)
        else None
    )
    if not isinstance(vision_model, dict):
        raise ValueError("Selected record has no VLM output; use a VLM method prediction file")
    active_response = vision_model.get("active_group_response")
    direct_route_response = vision_model.get("direct_path_response")
    if not isinstance(active_response, str) or not isinstance(direct_route_response, str):
        raise ValueError("Selected record is missing the raw VLM responses needed to replan")
    vlm_prediction = parse_prediction(active_response, direct_route_response)
    vlm_prediction["context"] = vision_model.get("context") or {}

    scene = parse_scene(json.dumps(ground_truth, ensure_ascii=False), row_index)
    context_key = _context_key(scene.interaction_type, scene.crowd_density)
    profile = load_navigation_profile(profile_path)
    vlm_interpretation: dict[str, Any] | None = None
    personalization_model: dict[str, Any] | None = None
    try:
        validate_instruction_scope(instruction)
        if mode == "deterministic":
            intent = interpret_preference(instruction, profile)
        else:
            if parquet_path is None:
                raise ValueError("--parquet is required for VLM personalization mode")
            if _image_bytes is None:
                source_annotation, image_bytes = get_snei_image(parquet_path, row_index)
            else:
                source_annotation = json.dumps(ground_truth, ensure_ascii=False)
                image_bytes = _image_bytes
            if json.loads(source_annotation) != ground_truth:
                raise ValueError(
                    "Selected prediction annotation does not match the supplied "
                    "Parquet row; refusing to personalize a different image"
                )
            vlm = _vlm_runner or LocalSocialNavigationVLM(
                revision=model_revision,
                offline=offline,
                model_path=model_path,
            )
            personalization_model = {
                "model_id": vlm.model_id,
                "model_revision": vlm.revision,
                "model_source": vlm.model_source,
                "device": str(vlm.device),
                "dtype": str(vlm.dtype),
                "prompt_version": PERSONALIZATION_PROMPT_VERSION,
                "generation": {"do_sample": False, "max_new_tokens": 180},
                "inference_mode": "local Transformers inference; no hosted inference API",
                "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
                "parquet_file": str(parquet_path.resolve()),
            }
            vlm_interpretation = vlm.interpret_personalization(
                image_bytes=image_bytes,
                instruction=instruction,
                context={
                    "interaction_type": scene.interaction_type,
                    "crowd_density": scene.crowd_density,
                },
                profile=profile.to_dict(),
            )
            intent = _apply_vlm_preference(vlm_interpretation, profile)
    except ValueError as error:
        if isinstance(error, ModelOutputError) and error.raw_response is not None:
            vlm_interpretation = {"raw_response": error.raw_response}
        _append_trace(
            trace_file,
            {
                "schema_version": 1,
                "event_type": "natural_language_personalization_and_replan",
                "status": "rejected",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "project_version": __version__,
                "input_interpreter": mode,
                "parser": (
                    "ads-deterministic-preference-parser/1"
                    if mode == "deterministic"
                    else None
                ),
                "instruction": instruction,
                "sample": {
                    "sample_id": record.get("sample_id"),
                    "dataset_id": (record.get("dataset") or {}).get("id", DATASET_ID),
                    "dataset_config": (record.get("dataset") or {}).get("config"),
                    "row_index": row_index,
                    "context_key": context_key,
                },
                "source_data": {
                    "dataset_metadata": record.get("dataset"),
                    "ground_truth": ground_truth,
                },
                "personalization_model": personalization_model,
                "vlm_interpretation": vlm_interpretation,
                "profile": {
                    "path": str(profile_path.resolve()),
                    "before": profile.to_dict(),
                    "after": profile.to_dict(),
                },
                "source_prediction": {
                    "file": str(prediction_file.resolve()),
                    "method": prediction.get("method"),
                    "previous_route": prediction.get("route_choice"),
                    "vlm_context_source_method": vlm_source_prediction.get("method"),
                    "vlm_context_source_file": (
                        str(_vlm_source_file.resolve())
                        if _vlm_source_file is not None
                        else str(
                            (
                                prediction_file.parent
                                / f"{vlm_source_prediction.get('method')}.jsonl"
                            ).resolve()
                        )
                        if _vlm_source_record is not None
                        else str(prediction_file.resolve())
                    ),
                    "vlm_active_group": vlm_prediction["active_group"],
                    "vlm_suggested_route": vlm_prediction["direct_path_choice"],
                    "raw_active_group_response": active_response,
                    "raw_direct_route_response": direct_route_response,
                },
                "plan": {
                    "status": "not_planned",
                    "reason": str(error),
                    "physical_clearance_measured": False,
                },
            },
        )
        raise

    updated_routes = dict(profile.preferred_routes)
    if intent.get("preferred_route") is not None:
        updated_routes[context_key] = str(intent["preferred_route"])
    updated_profile = replace(
        profile,
        preferred_routes=updated_routes,
        personal_space_buffer_bands=intent["personal_space_buffer_bands"],
        interaction_space_buffer_bands=intent["interaction_space_buffer_bands"],
    )

    library_path = requirement_library or DEFAULT_REQUIREMENT_LIBRARY
    library = load_requirement_library(library_path)
    requirements = infer_requirements(
        scene,
        active_interaction=vlm_prediction.get("context", {}).get("active_group", vlm_prediction["active_group"]) is not False,
        interactions=vlm_prediction.get("context", {}).get("interactions", []),
        profile=updated_profile,
        library_path=library_path,
    )
    paths = default_paths(relative=True)
    planning_preference_route = (
        _planning_preference_route or vlm_prediction["direct_path_choice"]
    )
    scores = score_risk_aware_paths(
        scene,
        paths,
        requirements,
        planning_preference_route,
        updated_profile,
    )
    route_choice = choose_risk_aware_path(
        scene,
        paths,
        requirements,
        planning_preference_route,
        updated_profile,
    )
    selected_score = next(
        (score for score in scores if score["path"] == route_choice), None
    )
    if route_choice == "wait":
        if not any(score["eligible"] for score in scores):
            rationale = "All moving candidates fail occupancy or hard social checks."
        elif updated_profile.preferred_routes.get(context_key) == "wait":
            rationale = "The updated profile requests waiting in this context."
        else:
            eligible = [score for score in scores if score["eligible"]]
            best_score = min(float(score["total_cost"]) for score in eligible)
            rationale = (
                f"The best eligible moving candidate cost {best_score:.3f}, meeting "
                f"the profile wait threshold {updated_profile.wait_cost:.3f}."
            )
    else:
        if selected_score is None:
            raise RuntimeError(f"Planner did not score selected route {route_choice!r}")
        rationale = (
            f"Selected the lowest-cost eligible symbolic lane "
            f"(score {float(selected_score['total_cost']):.3f}); hard-conflict "
            "candidates were excluded."
        )

    profile_before = profile.to_dict()
    profile_after = updated_profile.to_dict()
    feedback_event = {
        "schema_version": 1,
        "event_type": "natural_language_personalization_and_replan",
        "status": "accepted",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "project_version": __version__,
        "input_interpreter": mode,
        "parser": (
            "ads-deterministic-preference-parser/1"
            if mode == "deterministic"
            else None
        ),
        "instruction": instruction,
        "interpretation": intent["interpretation"],
        "personalization_model": personalization_model,
        "vlm_interpretation": vlm_interpretation,
        "sample": {
            "sample_id": record.get("sample_id"),
            "dataset_id": (record.get("dataset") or {}).get("id", DATASET_ID),
            "dataset_config": (record.get("dataset") or {}).get("config"),
            "row_index": row_index,
            "context_key": context_key,
        },
        "source_data": {
            "dataset_metadata": record.get("dataset"),
            "ground_truth": ground_truth,
        },
        "source_prediction": {
            "file": str(prediction_file.resolve()),
            "method": prediction.get("method"),
            "previous_route": prediction.get("route_choice"),
            "vlm_context_source_method": vlm_source_prediction.get("method"),
            "vlm_context_source_file": (
                str(_vlm_source_file.resolve())
                if _vlm_source_file is not None
                else str(
                    (
                        prediction_file.parent
                        / f"{vlm_source_prediction.get('method')}.jsonl"
                    ).resolve()
                )
                if _vlm_source_record is not None
                else str(prediction_file.resolve())
            ),
            "vlm_active_group": vlm_prediction["active_group"],
            "vlm_suggested_route": vlm_prediction["direct_path_choice"],
            "raw_active_group_response": active_response,
            "raw_direct_route_response": direct_route_response,
        },
        "profile": {
            "path": str(profile_path.resolve()),
            "before": profile_before,
            "after": profile_after,
        },
        "grounding": {
            "social_requirement_library": {
                "library_id": library["library_id"],
                "library_version": library["library_version"],
                "file": str(library_path.resolve()),
                "sha256": hashlib.sha256(library_path.read_bytes()).hexdigest(),
            },
            "relative_spatial_inputs": describe_relative_grounding(
                scene, vlm_prediction["active_group"]
            ),
            "requirements": [_requirement_record(item) for item in requirements],
        },
        "plan": {
            "method": "risk_aware_vlm",
            "route_choice": route_choice,
            "planner_preference_route": planning_preference_route,
            "planner_preference_source": (
                prediction.get("method")
                if _planning_preference_route is not None
                else "direct_vlm"
            ),
            "selected_route_score": selected_score,
            "candidate_scores": list(scores),
            "rationale": rationale,
            "physical_clearance_measured": False,
            "note": (
                "This is an evidence trace, not hidden model chain-of-thought. "
                "Spatial inputs are SNEI categorical annotations."
            ),
        },
    }

    if _save_profile:
        save_navigation_profile(profile_path, updated_profile)
    _append_trace(trace_file, feedback_event)

    return {
        "route_choice": route_choice,
        "context_key": context_key,
        "profile": profile_after,
        "interpretation": intent["interpretation"],
        "rationale": rationale,
        "trace_file": str(trace_file.resolve()),
    }


def _append_trace(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(event, ensure_ascii=False) + "\n")


def _apply_vlm_preference(
    interpretation: dict[str, Any], profile: NavigationProfile
) -> dict[str, Any]:
    personal_buffer = profile.personal_space_buffer_bands
    interaction_buffer = profile.interaction_space_buffer_bands
    target = interpretation["space_target"]
    delta = interpretation["space_delta"]
    if target == "personal":
        personal_buffer += delta
    elif target == "interaction":
        interaction_buffer += delta
    if personal_buffer not in range(3):
        raise ValueError(
            "VLM requested a personal-space buffer outside the supported range 0-2"
        )
    if interaction_buffer not in range(3):
        raise ValueError(
            "VLM requested an interaction-space buffer outside the supported range 0-2"
        )
    actions: list[str] = []
    route = interpretation["preferred_route"]
    if route is not None:
        actions.append(f"prefer {route} in the current Interaction_Type|Crowd Density context")
    if target is not None:
        field = f"{target}_space_buffer_bands"
        value = personal_buffer if target == "personal" else interaction_buffer
        actions.append(f"set {field} to {value}")
    return {
        "preferred_route": route,
        "personal_space_buffer_bands": personal_buffer,
        "interaction_space_buffer_bands": interaction_buffer,
        "interpretation": actions,
    }


def interpret_preference(
    instruction: str, profile: NavigationProfile
) -> dict[str, Any]:
    validate_instruction_scope(instruction)
    normalized = " ".join(instruction.lower().split())
    clauses = re.split(r"\s+(?:and|as well as)\s+|[;]\s*", normalized)
    if len(clauses) > 1:
        if len(clauses) != 2:
            raise ValueError("Use at most one route request and one space request")
        first, second = [interpret_preference(clause, profile) for clause in clauses]
        if bool(first["preferred_route"]) == bool(second["preferred_route"]):
            raise ValueError("Combine one route request with one space request")
        route, space = (first, second) if first["preferred_route"] else (second, first)
        if len(route["interpretation"]) != 1 or len(space["interpretation"]) != 1:
            raise ValueError("Use one preference per clause")
        return {**space, "preferred_route": route["preferred_route"],
                "interpretation": route["interpretation"] + space["interpretation"]}
    preferred_route: str | None = None
    route_match = _ROUTE_PREFERENCE.search(normalized)
    if route_match is not None:
        matched_routes = {
            _ROUTE_TERMS[term]
            for term in re.findall(
                r"\b(?:straight|forward|ahead|center|centre|bypass_left|left|"
                r"bypass_right|right|wait|stop)\b",
                normalized,
            )
        }
        if len(matched_routes) != 1:
            raise ValueError(
                "Instruction contains conflicting route preferences; state one route."
            )
        preferred_route = _ROUTE_TERMS[route_match.group(1)]

    space_delta: int | None = None
    if re.search(
        r"\b(more|extra|greater|increase|increased|wider)\b.{0,40}"
        r"\b(space|distance|room|buffer|berth)\b",
        normalized,
    ):
        space_delta = 1
    if re.search(
        r"\b(less|reduce|reduced|smaller|decrease|decreased)\b.{0,40}"
        r"\b(space|distance|room|buffer|berth)\b",
        normalized,
    ):
        if space_delta is not None:
            raise ValueError("Instruction asks for both more and less space.")
        space_delta = -1

    if re.search(r"\b(farther|further) away\b", normalized):
        if space_delta == -1:
            raise ValueError("Instruction contains conflicting space preferences")
        space_delta = 1
    personal_buffer = profile.personal_space_buffer_bands
    interaction_buffer = profile.interaction_space_buffer_bands
    changed_buffer: str | None = None
    if space_delta is not None:
        interaction_specific = bool(
            re.search(r"\b(groups?|conversations?|interactions?|social)\b", normalized)
        )
        changed_buffer = (
            "interaction_space_buffer_bands"
            if interaction_specific
            else "personal_space_buffer_bands"
        )
        before = (
            interaction_buffer
            if interaction_specific
            else personal_buffer
        )
        after = before + space_delta
        if after not in range(3):
            direction = "maximum" if space_delta > 0 else "minimum"
            raise ValueError(
                f"{changed_buffer} is already at its {direction} supported value ({before})."
            )
        if interaction_specific:
            interaction_buffer = after
        else:
            personal_buffer = after

    if preferred_route is None and space_delta is None:
        raise ValueError(
            "Could not map that instruction safely. Try one supported preference, "
            'for example "I prefer the right route" or "give people more space".'
        )
    if preferred_route is not None and preferred_route not in VALID_ROUTES:
        raise ValueError(f"Unsupported route preference: {preferred_route}")

    interpreted: list[str] = []
    if preferred_route is not None:
        interpreted.append(
            f"prefer {preferred_route} in the current Interaction_Type|Crowd Density context"
        )
    if changed_buffer is not None:
        interpreted.append(
            f"set {changed_buffer} to "
            f"{interaction_buffer if changed_buffer == 'interaction_space_buffer_bands' else personal_buffer}"
        )
    return {
        "preferred_route": preferred_route,
        "personal_space_buffer_bands": personal_buffer,
        "interaction_space_buffer_bands": interaction_buffer,
        "interpretation": interpreted,
    }


def _context_key(interaction_type: str, crowd_density: str) -> str:
    interaction = " ".join(interaction_type.lower().split())
    density = " ".join(crowd_density.lower().split())
    return f"{interaction}|{density}"


def _requirement_record(requirement: Any) -> dict[str, Any]:
    return {
        "requirement_id": requirement.requirement_id,
        "kind": requirement.kind,
        "participant_ids": list(requirement.participant_ids),
        "relative_cells": [list(cell) for cell in requirement.relative_cells],
        "grounding_evidence": list(requirement.grounding_evidence),
        "measurement_units": (
            "qualitative bearing-sector and distance-band cells"
            if requirement.relative_cells
            else None
        ),
    }


def validate_instruction_scope(instruction: str) -> None:
    normalized = instruction.lower()
    if re.search(r"\b(if|unless|except|until|when|otherwise)\b", normalized):
        raise ValueError("Conditional preferences are not supported by this profile schema")
    if re.search(r"\b(do not|don't|never|not|avoid)\b.{0,35}\b(left|right|straight|wait|stop)\b", normalized):
        raise ValueError("Negated route preferences need an explicit supported positive preference")
