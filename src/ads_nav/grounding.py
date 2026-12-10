from __future__ import annotations

from itertools import combinations
import json
import math
from pathlib import Path
from typing import Any

from ads_nav.profile import NavigationProfile
from ads_nav.types import Agent, Point, RelativePosition, Requirement, Scene

_SECTORS = (
    "front",
    "front_right",
    "right",
    "rear_right",
    "rear",
    "rear_left",
    "left",
    "front_left",
)
_RANGE_BANDS = ("near", "medium", "far")
DEFAULT_REQUIREMENT_LIBRARY = (
    Path(__file__).resolve().parents[2] / "configs" / "social_requirements.json"
)

if not DEFAULT_REQUIREMENT_LIBRARY.is_file():
    DEFAULT_REQUIREMENT_LIBRARY = Path(__file__).parent / "resources" / "social_requirements.json"


def load_requirement_library(path: Path | None = None) -> dict[str, Any]:
    library_path = path or DEFAULT_REQUIREMENT_LIBRARY
    try:
        library = json.loads(library_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read social requirement library {library_path}: {error}") from error
    if not isinstance(library, dict) or library.get("schema_version") != 1:
        raise ValueError(f"Unsupported social requirement library schema in {library_path}")
    rules = library.get("rules")
    if not isinstance(rules, list) or not all(isinstance(rule, dict) for rule in rules):
        raise ValueError(f"Social requirement library {library_path} must define a rules array")
    required = {"rule_id", "version", "kind", "trigger", "grounding_sources"}
    seen_kinds: set[str] = set()
    for rule in rules:
        if not required.issubset(rule):
            raise ValueError(f"Incomplete social requirement rule in {library_path}: {rule}")
        if rule["kind"] not in {"personal_space", "interaction_space", "viewing_region"}:
            raise ValueError(f"Unsupported social requirement kind: {rule['kind']}")
        if rule["kind"] in seen_kinds:
            raise ValueError(f"Duplicate social requirement kind: {rule['kind']}")
        seen_kinds.add(rule["kind"])
        if rule.get("severity", "hard") not in {"hard", "soft"}:
            raise ValueError("Requirement severity must be hard or soft")
        angular_steps = rule.get("base_angular_buffer_steps", 0)
        if (
            isinstance(angular_steps, bool)
            or not isinstance(angular_steps, int)
            or angular_steps not in range(5)
        ):
            raise ValueError(f"Invalid angular buffer for rule {rule['rule_id']}")
    return library


def infer_requirements(
    scene: Scene,
    *,
    active_interaction: bool | None = None,
    profile: NavigationProfile | None = None,
    library_path: Path | None = None,
    interactions: list[dict[str, Any]] | None = None,
) -> tuple[Requirement, ...]:
    """Ground versioned social rules in either categorical SNEI or synthetic geometry."""
    profile = profile or NavigationProfile()
    if interactions is not None:
        ids = {agent.agent_id for agent in scene.agents}
        for group in interactions:
            participants = group.get("participants", [])
            if len(participants) != len(set(participants)) or not set(participants) <= ids:
                raise ValueError("Interaction participants must be unique known IDs")
    library = load_requirement_library(library_path)
    if interactions is not None:
        from dataclasses import replace
        scene = replace(scene, metadata={**scene.metadata, "interactions": interactions})
    if scene.metadata.get("spatial_representation") == "qualitative_relative" or any(agent.relative_position is not None for agent in scene.agents) or scene.relative_obstacles:
        return _infer_relative_requirements(scene, profile, library, active_interaction)
    from dataclasses import replace
    rules = {rule["kind"]: rule for rule in library["rules"]}
    return tuple(replace(r, severity=rules.get(r.kind, {}).get("severity", "hard"))
                 for r in _infer_synthetic_requirements(scene, profile, active_interaction) if r.kind in rules)


def describe_relative_grounding(
    scene: Scene, active_interaction: bool | None = None
) -> dict[str, Any]:
    agents: list[dict[str, Any]] = []
    for agent in scene.agents:
        position = agent.relative_position
        explicit_ids = {identifier for group in scene.metadata.get("interactions", [])
                        if not group.get("uncertain", False) for identifier in group.get("participants", [])}
        selected = agent.agent_id in explicit_ids or (active_interaction is None and
                   agent.people_count > 1 and _is_engaged(agent.engagement))
        selected = selected and position is not None and position.distance_band != "unknown" and active_interaction is not False
        reason = "explicit associated participant or annotation group proxy" if selected else "no usable supported participant association"
        agents.append({
            "agent_id": agent.agent_id,
            "people_count": agent.people_count,
            "engagement_annotation": agent.engagement,
            "selected_for_interaction_grounding": selected,
            "selection_reason": reason,
            "relative_position": _position_record(position) if position else None,
        })
    obstacles = [
        {
            "obstacle_id": f"Obstacle{index}",
            "relative_position": _position_record(position),
        }
        for index, position in enumerate(scene.relative_obstacles, start=1)
    ]
    return {
        "representation": scene.metadata.get("spatial_representation"),
        "bearing_precedence": scene.metadata.get("bearing_precedence"),
        "active_interaction_gate": active_interaction,
        "agents": agents,
        "obstacles": obstacles,
        "metric_coordinates_inferred": False,
    }


def _infer_relative_requirements(
    scene: Scene,
    profile: NavigationProfile,
    library: dict[str, Any],
    active_interaction: bool | None,
    *, lateral_comfort: bool = False,
) -> tuple[Requirement, ...]:
    rules = {rule["kind"]: rule for rule in library["rules"]}
    personal_rule = rules.get("personal_space")
    interaction_rule = rules.get("interaction_space")
    requirements: list[Requirement] = []
    for agent in scene.agents:
        position = agent.relative_position
        if personal_rule is None or position is None:
            continue
        if position.distance_band == "unknown":
            continue
        buffer = _validated_buffer(profile.personal_space_buffer_bands)
        cells = _expand_cells(
            position,
            int(personal_rule.get("base_angular_buffer_steps", 0)) + (buffer if lateral_comfort else 0),
            buffer,
        )
        requirements.append(
            _relative_requirement(
                personal_rule,
                (agent.agent_id,),
                cells,
                ({
                    "agent_id": agent.agent_id,
                    "selector": personal_rule["participant_selector"],
                    "source_fields": list(position.source_fields),
                    "position": _position_record(position),
                    "generated_cells": [list(cell) for cell in cells],
                },),
                library,
            )
        )

    if interaction_rule is None or active_interaction is False:
        return tuple(requirements)
    groups: list[tuple[Agent, ...]] = []
    by_id = {agent.agent_id: agent for agent in scene.agents}
    # Explicit associations are the only source of relationships between records.
    for interaction in scene.metadata.get("interactions", []):
        ids = interaction.get("participants", [])
        if interaction.get("uncertain", False) or not ids or len(ids) != len(set(ids)):
            continue
        if any(identifier not in by_id for identifier in ids):
            raise ValueError("Unknown interaction participant")
        members = tuple(by_id[identifier] for identifier in sorted(ids))
        if sum(member.people_count for member in members) >= 2:
            groups.append(members)
    # A grouped annotation represents one entity with multiple people, not all
    # combinations of unrelated individual records. This is a declared proxy.
    if active_interaction is None and not groups:
        groups = [(agent,) for agent in scene.agents
                  if agent.people_count > 1 and _is_engaged(agent.engagement)]
    groups = list({tuple(a.agent_id for a in group): group for group in groups}.values())
    selector = "explicit_participant_association_or_annotated_group_entity"
    buffer = _validated_buffer(profile.interaction_space_buffer_bands)
    for members in groups:
        cells: set[tuple[str, str]] = set()
        evidence = []
        for agent in members:
            position = agent.relative_position
            if position is None or position.distance_band == "unknown":
                continue
            member_cells = _expand_cells(
                position,
                int(interaction_rule.get("base_angular_buffer_steps", 0)) + (buffer if lateral_comfort else 0),
                buffer,
            )
            cells.update(member_cells)
            evidence.append({
                "agent_id": agent.agent_id,
                "selector": selector,
                "source_fields": list(position.source_fields),
                "position": _position_record(position),
                "generated_cells": [list(cell) for cell in member_cells],
            })
        if not cells:
            continue
        participant_ids = tuple(agent.agent_id for agent in members)
        requirements.append(
            _relative_requirement(
                interaction_rule,
                participant_ids,
                tuple(sorted(cells)),
                tuple(evidence),
                library,
            )
        )
    return tuple(requirements)


def _relative_requirement(
    rule: dict[str, Any],
    participant_ids: tuple[str, ...],
    cells: tuple[tuple[str, str], ...],
    evidence: tuple[dict[str, Any], ...],
    library: dict[str, Any],
) -> Requirement:
    return Requirement(
        requirement_id=f"{rule['rule_id']}:{':'.join(participant_ids)}",
        kind=str(rule["kind"]),
        participant_ids=participant_ids,
        relative_cells=cells,
        severity=str(rule.get("severity", "hard")),
        grounding_evidence=({
            "rule_id": rule["rule_id"],
            "rule_version": rule["version"],
            "library_id": library["library_id"],
            "library_version": library["library_version"],
            "trigger": rule["trigger"],
            "participant_selector": rule["participant_selector"],
            "grounding_sources": rule["grounding_sources"],
            "uncertainty": rule["uncertainty"],
            "participants": list(evidence),
        },),
    )


def _expand_cells(
    position: RelativePosition,
    angular_steps: int,
    range_steps: int,
) -> tuple[tuple[str, str], ...]:
    sector_index = _SECTORS.index(position.bearing_sector)
    band_index = _RANGE_BANDS.index(position.distance_band)
    cells = []
    for sector_offset in range(-angular_steps, angular_steps + 1):
        sector = _SECTORS[(sector_index + sector_offset) % len(_SECTORS)]
        for band_offset in range(-range_steps, range_steps + 1):
            candidate_band = band_index + band_offset
            if 0 <= candidate_band < len(_RANGE_BANDS):
                cells.append((sector, _RANGE_BANDS[candidate_band]))
    return tuple(sorted(set(cells)))


def _position_record(position: RelativePosition) -> dict[str, Any]:
    return {
        "bearing_sector": position.bearing_sector,
        "cardinal": position.cardinal,
        "egocentric_terms": position.egocentric_terms,
        "clock_position": position.clock_position,
        "degree_label": position.degree_label,
        "selected_bearing_source": position.selected_bearing_source,
        "bearing_conflict": position.bearing_conflict,
        "distance_range": position.distance_range,
        "distance_descriptor": position.distance_descriptor,
        "distance_band": position.distance_band,
        "source_fields": list(position.source_fields),
    }


def _infer_synthetic_requirements(
    scene: Scene,
    profile: NavigationProfile,
    active_interaction: bool | None,
) -> tuple[Requirement, ...]:
    """Metric points occur only in controlled simulator scenes, never parsed SNEI rows."""
    requirements: list[Requirement] = []
    dense_scene = scene.crowd_density.lower() in {"high", "very high"}
    engaged_agents = [agent for agent in scene.agents if _is_engaged(agent.engagement)]
    for agent in scene.agents:
        if agent.position is None:
            continue
        radius = 0.65 + 0.15 * profile.personal_space_buffer_bands
        if dense_scene:
            radius = max(radius, 0.8)
        requirements.append(
            Requirement(
                requirement_id=f"personal:{agent.agent_id}",
                kind="personal_space",
                participant_ids=(agent.agent_id,),
                center=agent.position,
                radius=radius,
            )
        )
    explicit = scene.metadata.get("interactions", [])
    associated_ids = {identifier for group in explicit if not group.get("uncertain", False)
                      for identifier in group.get("participants", [])}
    if active_interaction is True or (active_interaction is None and explicit):
        members = tuple(agent for agent in scene.agents if agent.agent_id in associated_ids)
    elif active_interaction is None:
        members = tuple(engaged_agents)
    else:
        members = ()
    allowed = {frozenset(pair) for group in explicit if not group.get("uncertain", False)
               for pair in combinations(group.get("participants", []), 2)}
    for first, second in combinations(members, 2):
        if frozenset((first.agent_id, second.agent_id)) not in allowed and (active_interaction is not None or len(members) != 2):
            continue
        if first.position is None or second.position is None:
            continue
        if math.dist((first.position.x, first.position.y), (second.position.x, second.position.y)) > 2.5:
            continue
        requirements.append(
            Requirement(
                requirement_id=f"interaction:{first.agent_id}:{second.agent_id}",
                kind="interaction_space",
                participant_ids=(first.agent_id, second.agent_id),
                segment_start=first.position,
                segment_end=second.position,
                radius=0.65 + 0.15 * profile.interaction_space_buffer_bands,
            )
        )
    if active_interaction is True or active_interaction is None:
        selected_members = tuple(members)
        for agent in selected_members:
            if agent.position is not None and agent.people_count > 1:
                requirements.append(
                    Requirement(
                        requirement_id=f"interaction:{agent.agent_id}:group",
                        kind="interaction_space",
                        participant_ids=(agent.agent_id,),
                        center=agent.position,
                        radius=0.75 + 0.2 * math.sqrt(agent.people_count),
                    )
                )
    photo_context = " ".join((scene.interaction_type, scene.perception)).lower()
    by_id = {agent.agent_id: agent for agent in scene.agents}
    photo_groups = [tuple(by_id[identifier] for identifier in group.get("participants", []))
                    for group in explicit if group.get("type") == "photography" and not group.get("uncertain", False)]
    if not explicit and active_interaction is None and any(word in photo_context for word in ("photograph", "photography", "camera")):
        photo_groups = [tuple(agent for agent in scene.agents if agent.role in {"photographer", "subject"})]
    for photo_agents in photo_groups if active_interaction is not False else []:
        photographers = [agent for agent in photo_agents if agent.role == "photographer"]
        subjects = [agent for agent in photo_agents if agent.role == "subject"]
        if len(photographers) == 1 and len(subjects) == 1:
            photographer, subject = photographers[0], subjects[0]
            if photographer.position is not None and subject.position is not None:
                direction = Point(
                    subject.position.x - photographer.position.x,
                    subject.position.y - photographer.position.y,
                )
                requirements.append(
                    Requirement(
                        requirement_id=f"photo-line:{photographer.agent_id}:{subject.agent_id}",
                        kind="interaction_space",
                        participant_ids=(photographer.agent_id, subject.agent_id),
                        segment_start=photographer.position,
                        segment_end=subject.position,
                        radius=0.4,
                    )
                )
                requirements.append(
                    Requirement(
                        requirement_id=f"photo-view:{photographer.agent_id}:{subject.agent_id}",
                        kind="viewing_region",
                        participant_ids=(photographer.agent_id, subject.agent_id),
                        center=subject.position,
                        direction=direction,
                        max_range=4.0,
                        half_angle_degrees=40.0,
                    )
                )
    return tuple(requirements)


def _validated_buffer(value: int) -> int:
    if isinstance(value, bool) or value not in range(3):
        raise ValueError("relative-space buffer levels must be integers from 0 to 2")
    return value


def _is_engaged(label: str) -> bool:
    from ads_nav.dataset import engagement_state
    return engagement_state(label) is True
