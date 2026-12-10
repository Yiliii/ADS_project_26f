from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True)
class RelativePosition:
    bearing_sector: str
    cardinal: str
    egocentric_terms: str
    clock_position: str
    degree_label: str
    selected_bearing_source: str
    bearing_conflict: bool
    distance_range: str
    distance_descriptor: str
    distance_band: str
    source_fields: tuple[str, ...]


@dataclass(frozen=True)
class Agent:
    agent_id: str
    position: Point | None
    proximity: str
    kind: str
    engagement: str
    people_count: int
    role: str = ""
    relative_position: RelativePosition | None = None


@dataclass(frozen=True)
class Scene:
    sample_id: str
    interaction_type: str
    crowd_density: str
    perception: str
    robot_intention: str
    agents: tuple[Agent, ...]
    obstacles: tuple[Point, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)
    relative_obstacles: tuple[RelativePosition, ...] = ()


@dataclass(frozen=True)
class Requirement:
    requirement_id: str
    kind: str
    participant_ids: tuple[str, ...]
    radius: float = 0.0
    center: Point | None = None
    segment_start: Point | None = None
    segment_end: Point | None = None
    direction: Point | None = None
    max_range: float = 0.0
    half_angle_degrees: float = 0.0
    relative_cells: tuple[tuple[str, str], ...] = ()
    grounding_evidence: tuple[dict[str, object], ...] = ()
    severity: str = "hard"


@dataclass(frozen=True)
class CandidatePath:
    name: str
    points: tuple[Point, ...]
    length: float
    relative_lane: str | None = None


@dataclass(frozen=True)
class PathAssessment:
    path: CandidatePath
    accepted: bool
    physical_collision: bool
    violation_ids: tuple[str, ...]
    relative_conflict: bool = False


@dataclass(frozen=True)
class SceneResult:
    scene: Scene
    requirements: tuple[Requirement, ...]
    geometry_choice: str
    proxemics_choice: str
    proposed_choice: str
    path_assessments: dict[str, tuple[PathAssessment, ...]]
    target_intention: str | None
    metadata: dict[str, object] = field(default_factory=dict)
