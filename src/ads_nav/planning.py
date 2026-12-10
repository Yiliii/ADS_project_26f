from __future__ import annotations

import math

from ads_nav.types import CandidatePath, PathAssessment, Point, Requirement, Scene
from ads_nav.profile import NavigationProfile

START_Y = 0.0
GOAL_Y = 6.0
PHYSICAL_CLEARANCE = 0.35
PROXEMIC_CLEARANCE = 0.75
VIEWING_REGION_COST = 1.5
_RELATIVE_SECTORS = (
    "front",
    "front_right",
    "right",
    "rear_right",
    "rear",
    "rear_left",
    "left",
    "front_left",
)
_RELATIVE_BANDS = ("near", "medium", "far")
_SECTOR_LANES = {
    "front": "center",
    "rear": "center",
    "front_left": "left",
    "left": "left",
    "rear_left": "left",
    "front_right": "right",
    "right": "right",
    "rear_right": "right",
}


def make_path(name: str, lateral_offset: float, point_count: int = 61) -> CandidatePath:
    if point_count < 2:
        raise ValueError("point_count must be at least 2")
    points = tuple(
        Point(
            x=lateral_offset * math.sin(math.pi * index / (point_count - 1)),
            y=START_Y + (GOAL_Y - START_Y) * index / (point_count - 1),
        )
        for index in range(point_count)
    )
    length = sum(_distance(left, right) for left, right in zip(points, points[1:]))
    return CandidatePath(name=name, points=points, length=length)


def default_paths(*, relative: bool = False) -> tuple[CandidatePath, ...]:
    if relative:
        return (
            CandidatePath("straight", (), 1.0, "center"),
            CandidatePath("bypass_left", (), 1.25, "left"),
            CandidatePath("bypass_right", (), 1.25, "right"),
        )
    return (
        make_path("straight", 0.0),
        make_path("bypass_left", -2.5),
        make_path("bypass_right", 2.5),
    )


def assess_path(
    scene: Scene,
    path: CandidatePath,
    requirements: tuple[Requirement, ...],
    method: str,
) -> PathAssessment:
    if method not in {"geometry", "proxemics", "proposed"}:
        raise ValueError(f"Unsupported assessment method: {method}")

    if scene.metadata.get("spatial_representation") == "qualitative_relative":
        return _assess_relative_path(scene, path, requirements, method)

    physical_collision = any(
        _distance_to_path(path, obstacle) <= PHYSICAL_CLEARANCE for obstacle in scene.obstacles
    ) or any(
        agent.position is not None
        and _distance_to_path(path, agent.position) <= PHYSICAL_CLEARANCE
        for agent in scene.agents
    )
    violation_ids: list[str] = []
    if physical_collision:
        violation_ids.append("physical_collision")

    if method == "proxemics":
        for agent in scene.agents:
            if (
                agent.position is not None
                and _distance_to_path(path, agent.position) <= PROXEMIC_CLEARANCE
            ):
                violation_ids.append(f"proxemics:{agent.agent_id}")
    elif method == "proposed":
        for requirement in requirements:
            if _violates(path, requirement):
                violation_ids.append(requirement.requirement_id)

    return PathAssessment(
        path=path,
        accepted=not violation_ids,
        physical_collision=physical_collision,
        violation_ids=tuple(violation_ids),
    )


def _assess_relative_path(
    scene: Scene,
    path: CandidatePath,
    requirements: tuple[Requirement, ...],
    method: str,
) -> PathAssessment:
    violations: list[str] = []
    for agent in scene.agents:
        position = agent.relative_position
        if position is None or position.distance_band == "unknown":
            continue
        if _route_occupies(path, position.bearing_sector, position.distance_band):
            violations.append(f"possible_relative_occupancy:{agent.agent_id}")
        if method == "proxemics" and _relative_proxemics_overlap(
            path, position.bearing_sector, position.distance_band
        ):
            violations.append(f"proxemics:{agent.agent_id}")
    for index, obstacle in enumerate(scene.relative_obstacles, start=1):
        if obstacle.distance_band != "unknown" and _route_occupies(
            path, obstacle.bearing_sector, obstacle.distance_band
        ):
            violations.append(f"possible_relative_occupancy:Obstacle{index}")
    if method == "proposed":
        for requirement in requirements:
            if _relative_requirement_conflicts(path, requirement):
                violations.append(requirement.requirement_id)
    relative_conflict = any(
        violation.startswith("possible_relative_occupancy:")
        for violation in violations
    )
    return PathAssessment(
        path=path,
        accepted=not violations,
        physical_collision=False,
        violation_ids=tuple(violations),
        relative_conflict=relative_conflict,
    )


def choose_path(assessments: tuple[PathAssessment, ...]) -> str:
    """Return the shortest accepted candidate name, or ``wait`` if none is safe."""
    accepted = [assessment.path for assessment in assessments if assessment.accepted]
    if not accepted:
        return "wait"
    chosen = min(accepted, key=lambda path: (path.length, path.name))
    return chosen.name


def score_risk_aware_paths(
    scene: Scene,
    paths: tuple[CandidatePath, ...],
    requirements: tuple[Requirement, ...],
    preferred_path: str | None = None,
    profile: NavigationProfile | None = None,
    *,
    enforce_hard: bool = True,
) -> tuple[dict[str, object], ...]:
    """Return auditable route scores; physical collisions remain hard rejections."""
    profile = profile or NavigationProfile()
    path_names = {path.name for path in paths}
    scored: list[dict[str, object]] = []

    hard_requirements = tuple(r for r in requirements if r.severity == "hard")
    assessments = [assess_path(scene, path, hard_requirements if enforce_hard else (),
                               "proposed" if enforce_hard else "geometry") for path in paths]
    eligible_names = {assessment.path.name for assessment in assessments if assessment.accepted}
    for path, assessment in zip(paths, assessments):
        relative = scene.metadata.get("spatial_representation") == "qualitative_relative"
        requirement_measurements = [
            measure_requirement_path(path, requirement)
            for requirement in requirements
        ]
        social_cost = 0.0
        intrusions: list[dict[str, object]] = []
        charged_cells: set[tuple[str, str]] = set()
        for requirement, measurement in zip(requirements, requirement_measurements):
            if requirement.kind in {"personal_space", "interaction_space"}:
                if relative:
                    overlap = {cell for cell in requirement.relative_cells if _route_occupies(path, *cell)}
                    conflict_count = len(overlap - charged_cells)
                    charged_cells.update(overlap)
                    cost = profile.social_intrusion_weight * conflict_count
                    social_cost += cost
                    if conflict_count:
                        intrusions.append(
                            {
                                "requirement_id": requirement.requirement_id,
                                "kind": requirement.kind,
                                "overlapping_relative_cells": conflict_count,
                                "cost": cost,
                            }
                        )
                    continue
                if "clearance_m" not in measurement:
                    continue
                clearance = float(measurement["clearance_m"])
                penetration = max(0.0, -clearance)
                cost = (
                    profile.social_intrusion_weight
                    * penetration**2
                    / max(requirement.radius, 0.25)
                )
                social_cost += cost
                if penetration > 0:
                    intrusions.append(
                        {
                            "requirement_id": requirement.requirement_id,
                            "kind": requirement.kind,
                            "clearance_m": clearance,
                            "penetration_m": penetration,
                            "cost_m_equivalent": cost,
                        }
                    )
            elif requirement.kind == "viewing_region" and measurement["violated"]:
                social_cost += VIEWING_REGION_COST
                intrusions.append(
                    {
                        "requirement_id": requirement.requirement_id,
                        "kind": requirement.kind,
                        "cost_m_equivalent": VIEWING_REGION_COST,
                    }
                )

        model_preference_cost = (
            profile.vlm_route_preference_weight
            if preferred_path in path_names and path.name != preferred_path
            else 0.0
        )
        user_preference = profile.preferred_routes.get(_profile_context_key(scene), "")
        user_preference_cost = (
            profile.user_feedback_weight
            if user_preference in eligible_names and path.name != user_preference
            else 0.0
        )
        total_cost = path.length + social_cost + model_preference_cost
        total_cost += user_preference_cost
        scored.append(
            {
                "path": path.name,
                "route_effort": path.length,
                "physical_collision": (
                    assessment.physical_collision if not relative else None
                ),
                "physical_collision_measured": not relative,
                "possible_relative_occupancy_conflict": assessment.relative_conflict,
                "hard_conflict_ids": list(assessment.violation_ids),
                "spatial_evidence": path_scene_clearances(scene, path),
                "requirement_measurements": requirement_measurements,
                "social_intrusions": intrusions,
                "social_cost": social_cost,
                "model_preference_cost": model_preference_cost,
                "user_feedback_preference": user_preference or None,
                "user_preference_cost": user_preference_cost,
                "total_cost": total_cost,
                "eligible": assessment.accepted,
                "hard_constraints_enforced": enforce_hard,
            }
        )
    return tuple(scored)


def choose_risk_aware_path(
    scene: Scene,
    paths: tuple[CandidatePath, ...],
    requirements: tuple[Requirement, ...],
    preferred_path: str | None = None,
    profile: NavigationProfile | None = None,
) -> str:
    """Choose the lowest-cost physically clear path, or wait above its cost threshold."""
    profile = profile or NavigationProfile()
    if profile.preferred_routes.get(_profile_context_key(scene)) == "wait":
        return "wait"
    scored = score_risk_aware_paths(
        scene, paths, requirements, preferred_path, profile
    )
    safe = [item for item in scored if item["eligible"]]
    if not safe:
        return "wait"
    best = min(
        safe,
        key=lambda item: (
            float(item["total_cost"]),
            float(item["route_effort"]),
            str(item["path"]),
        ),
    )
    if float(best["total_cost"]) >= profile.wait_cost:
        return "wait"
    return str(best["path"])


def path_scene_clearances(
    scene: Scene, path: CandidatePath
) -> list[dict[str, object]]:
    if scene.metadata.get("spatial_representation") == "qualitative_relative":
        records: list[dict[str, object]] = []
        for agent in scene.agents:
            position = agent.relative_position
            if position is None:
                continue
            records.append({
                "object_type": "agent",
                "object_id": agent.agent_id,
                "relative_position": _relative_position_record(position),
                "possible_relative_occupancy_conflict": _route_occupies(
                    path, position.bearing_sector, position.distance_band
                ),
                "physical_clearance_measured": False,
            })
        for index, position in enumerate(scene.relative_obstacles, start=1):
            records.append({
                "object_type": "obstacle",
                "object_id": f"Obstacle{index}",
                "relative_position": _relative_position_record(position),
                "possible_relative_occupancy_conflict": (
                    position.distance_band != "unknown"
                    and _route_occupies(path, position.bearing_sector, position.distance_band)
                ),
                "physical_clearance_measured": False,
            })
        return records
    clearances: list[dict[str, object]] = []
    for agent in scene.agents:
        if agent.position is None:
            continue
        distance = _distance_to_path(path, agent.position)
        clearances.append(
            {
                "object_type": "agent",
                "object_id": agent.agent_id,
                "position_m": {"x": agent.position.x, "y": agent.position.y},
                "distance_to_path_m": distance,
                "physical_clearance_m": PHYSICAL_CLEARANCE,
                "physical_collision": distance <= PHYSICAL_CLEARANCE,
                "proxemics_clearance_m": PROXEMIC_CLEARANCE,
                "proxemics_violation": distance <= PROXEMIC_CLEARANCE,
            }
        )
    for index, obstacle in enumerate(scene.obstacles, start=1):
        distance = _distance_to_path(path, obstacle)
        clearances.append(
            {
                "object_type": "obstacle",
                "object_id": f"Obstacle{index}",
                "position_m": {"x": obstacle.x, "y": obstacle.y},
                "distance_to_path_m": distance,
                "physical_clearance_m": PHYSICAL_CLEARANCE,
                "physical_collision": distance <= PHYSICAL_CLEARANCE,
            }
        )
    return clearances


def measure_requirement_path(
    path: CandidatePath, requirement: Requirement
) -> dict[str, object]:
    measurement: dict[str, object] = {
        "requirement_id": requirement.requirement_id,
        "kind": requirement.kind,
    }
    if requirement.kind in {"personal_space", "interaction_space"}:
        if requirement.relative_cells:
            conflicts = [
                (sector, band)
                for sector, band in requirement.relative_cells
                if _route_occupies(path, sector, band)
            ]
            measurement.update({
                "measurement_basis": "qualitative_relative_sector_and_distance_band",
                "relative_cells": [list(cell) for cell in requirement.relative_cells],
                "overlapping_relative_cells": len(conflicts),
                "overlapping_cells": [list(cell) for cell in conflicts],
                "violated": bool(conflicts),
                "measurement_available": True,
            })
            return measurement
        if requirement.center is not None:
            distance = _distance_to_path(path, requirement.center)
        elif (
            requirement.segment_start is not None
            and requirement.segment_end is not None
        ):
            distance = _segment_distance_to_path(
                path, requirement.segment_start, requirement.segment_end
            )
        else:
            measurement["violated"] = False
            measurement["measurement_available"] = False
            return measurement
        clearance = distance - requirement.radius
        measurement.update(
            {
                "distance_to_space_m": distance,
                "radius_m": requirement.radius,
                "clearance_m": clearance,
                "violated": clearance <= 0,
            }
        )
    elif requirement.kind == "viewing_region":
        measurement.update(
            {
                "entered_region": _violates(path, requirement),
                "violated": _violates(path, requirement),
                "measurement_available": True,
            }
        )
    else:
        measurement["violated"] = False
        measurement["measurement_available"] = False
    return measurement


def action_class(path_name: str) -> str:
    if path_name == "wait":
        return "wait"
    if path_name == "straight":
        return "straight"
    return "bypass"


def intention_class(label: str) -> str | None:
    normalized = label.lower()
    if "wait" in normalized:
        return "wait"
    if any(term in normalized for term in ("bypass", "avoid", "maintain distance")):
        return "bypass"
    if any(term in normalized for term in ("straight", "forward", "follow", "continue")):
        return "straight"
    return None


def _violates(path: CandidatePath, requirement: Requirement) -> bool:
    if requirement.kind in {"personal_space", "interaction_space"}:
        if requirement.relative_cells:
            return _relative_requirement_conflicts(path, requirement)
        if requirement.center is not None:
            return _distance_to_path(path, requirement.center) <= requirement.radius
        if requirement.segment_start is not None and requirement.segment_end is not None:
            return _segment_distance_to_path(
                path, requirement.segment_start, requirement.segment_end
            ) <= requirement.radius
        return False
    if requirement.kind == "viewing_region":
        if requirement.center is None or requirement.direction is None:
            return False
        direction_length = math.hypot(requirement.direction.x, requirement.direction.y)
        if direction_length == 0:
            return False
        unit_x = requirement.direction.x / direction_length
        unit_y = requirement.direction.y / direction_length
        half_angle = math.radians(requirement.half_angle_degrees)
        def inside(point: Point) -> bool:
            dx, dy = point.x - requirement.center.x, point.y - requirement.center.y
            projection = dx * unit_x + dy * unit_y
            perpendicular = abs(dx * unit_y - dy * unit_x)
            return 0 <= projection <= requirement.max_range and perpendicular <= projection * math.tan(half_angle)
        tip = requirement.center
        reach = requirement.max_range
        width = reach * math.tan(half_angle)
        left = Point(tip.x + reach * unit_x - width * unit_y, tip.y + reach * unit_y + width * unit_x)
        right = Point(tip.x + reach * unit_x + width * unit_y, tip.y + reach * unit_y - width * unit_x)
        if any(inside(point) for point in path.points):
            return True
        return any(_segments_intersect(start, end, a, b)
                   for start, end in zip(path.points, path.points[1:])
                   for a, b in ((tip, left), (left, right), (right, tip)))

    return False


def _relative_requirement_conflicts(
    path: CandidatePath, requirement: Requirement
) -> bool:
    return any(
        _route_occupies(path, sector, band)
        for sector, band in requirement.relative_cells
    )


def _route_occupies(path: CandidatePath, sector: str, distance_band: str) -> bool:
    if distance_band not in _RELATIVE_BANDS:
        return False
    lane = _SECTOR_LANES.get(sector)
    if lane is None:
        return False
    # Forward travel uses frontal cells only. No shared near-center assumption.
    if sector not in {"front", "front_left", "front_right"}:
        return False
    return path.relative_lane == lane


def _relative_proxemics_overlap(
    path: CandidatePath, sector: str, distance_band: str
) -> bool:
    if distance_band == "unknown":
        return False
    sector_index = _RELATIVE_SECTORS.index(sector)
    route_lane = path.relative_lane
    target_sectors = {
        _RELATIVE_SECTORS[(sector_index + offset) % len(_RELATIVE_SECTORS)]
        for offset in (-1, 0, 1)
    }
    return any(_route_occupies(path, target, distance_band) for target in target_sectors)


def _relative_position_record(position: object) -> dict[str, object]:
    return {
        "bearing_sector": getattr(position, "bearing_sector"),
        "cardinal": getattr(position, "cardinal"),
        "egocentric_terms": getattr(position, "egocentric_terms"),
        "clock_position": getattr(position, "clock_position"),
        "degree_label": getattr(position, "degree_label"),
        "selected_bearing_source": getattr(position, "selected_bearing_source"),
        "bearing_conflict": getattr(position, "bearing_conflict"),
        "distance_range": getattr(position, "distance_range"),
        "distance_descriptor": getattr(position, "distance_descriptor"),
        "distance_band": getattr(position, "distance_band"),
    }


def _profile_context_key(scene: Scene) -> str:
    interaction_type = " ".join(scene.interaction_type.lower().split())
    crowd_density = " ".join(scene.crowd_density.lower().split())
    return f"{interaction_type}|{crowd_density}"


def _distance_to_path(path: CandidatePath, point: Point) -> float:
    return min(
        _point_segment_distance(point, start, end)
        for start, end in zip(path.points, path.points[1:])
    )


def _segment_distance_to_path(
    path: CandidatePath, first_start: Point, first_end: Point
) -> float:
    best = math.inf
    for start, end in zip(path.points, path.points[1:]):
        best = min(best, _segment_segment_distance(start, end, first_start, first_end))
    return best


def _point_segment_distance(point: Point, start: Point, end: Point) -> float:
    delta_x = end.x - start.x
    delta_y = end.y - start.y
    length_squared = delta_x * delta_x + delta_y * delta_y
    if length_squared == 0:
        return _distance(point, start)
    projection = max(
        0.0,
        min(
            1.0,
            ((point.x - start.x) * delta_x + (point.y - start.y) * delta_y)
            / length_squared,
        ),
    )
    nearest = Point(start.x + projection * delta_x, start.y + projection * delta_y)
    return _distance(point, nearest)


def _segment_segment_distance(a: Point, b: Point, c: Point, d: Point) -> float:
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _point_segment_distance(a, c, d),
        _point_segment_distance(b, c, d),
        _point_segment_distance(c, a, b),
        _point_segment_distance(d, a, b),
    )


def _segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    def orientation(p: Point, q: Point, r: Point) -> float:
        return (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)

    ab_c = orientation(a, b, c)
    ab_d = orientation(a, b, d)
    cd_a = orientation(c, d, a)
    cd_b = orientation(c, d, b)
    epsilon = 1e-10
    if ab_c * ab_d < -epsilon and cd_a * cd_b < -epsilon:
        return True
    return any(
        abs(value) <= epsilon and _on_segment(p, q, r)
        for value, p, q, r in (
            (ab_c, a, b, c),
            (ab_d, a, b, d),
            (cd_a, c, d, a),
            (cd_b, c, d, b),
        )
    )


def _on_segment(start: Point, end: Point, point: Point) -> bool:
    epsilon = 1e-10
    return (
        min(start.x, end.x) - epsilon <= point.x <= max(start.x, end.x) + epsilon
        and min(start.y, end.y) - epsilon <= point.y <= max(start.y, end.y) + epsilon
    )


def _distance(left: Point, right: Point) -> float:
    return math.hypot(left.x - right.x, left.y - right.y)
