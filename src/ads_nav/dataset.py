from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

from ads_nav.types import Agent, RelativePosition, Scene

DATASET_ID = "amir-pyh/SNEI"
DATASET_REVISION = "e56f69b86e93d3f47161cba7d3fa454a5a016818"
CONFIG_FILES = {
    "default": "data/train-00000-of-00001.parquet",
    "batch2": "batch2/train-00000-of-00001.parquet",
}

_CARDINAL_SECTORS = {
    "north": "front",
    "northeast": "front_right",
    "east": "right",
    "southeast": "rear_right",
    "south": "rear",
    "southwest": "rear_left",
    "west": "left",
    "northwest": "front_left",
}
_EGOCENTRIC_SECTORS = {
    "infront": "front",
    "infrontleft": "front_left",
    "infrontright": "front_right",
    "left": "left",
    "right": "right",
    "behind": "rear",
    "behindleft": "rear_left",
    "behindright": "rear_right",
}
_CLOCK_SECTORS = {
    12: "front",
    1: "front_right",
    2: "front_right",
    3: "right",
    4: "rear_right",
    5: "rear_right",
    6: "rear",
    7: "rear_left",
    8: "rear_left",
    9: "left",
    10: "front_left",
    11: "front_left",
}


def download_dataset(
    config: str,
    data_dir: Path,
    revision: str = DATASET_REVISION,
) -> Path:
    """Download one SNEI Parquet config into data_dir using the Hub cache."""
    if config not in CONFIG_FILES:
        raise ValueError(f"Unknown SNEI config {config!r}; choose from {sorted(CONFIG_FILES)}")
    data_dir.mkdir(parents=True, exist_ok=True)
    return Path(
        hf_hub_download(
            repo_id=DATASET_ID,
            filename=CONFIG_FILES[config],
            repo_type="dataset",
            revision=revision,
            local_dir=data_dir,
        )
    )


def iter_ground_truth(path: Path) -> Iterator[tuple[int, str]]:
    """Yield (Parquet row index, annotation JSON) without loading image bytes."""
    parquet = pq.ParquetFile(path)
    row_index = 0
    for batch in parquet.iter_batches(columns=["ground_truth"], batch_size=128):
        for value in batch.column(0).to_pylist():
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            yield row_index, value if isinstance(value, str) else ""
            row_index += 1


def iter_snei_records(path: Path) -> Iterator[tuple[int, str, bytes | None]]:
    """Yield row index, annotation JSON, and embedded image bytes."""
    parquet = pq.ParquetFile(path)
    row_index = 0
    for batch in parquet.iter_batches(
        columns=["ground_truth", "image"], batch_size=16
    ):
        annotations = batch.column(0).to_pylist()
        images = batch.column(1).to_pylist()
        for annotation, image in zip(annotations, images):
            if isinstance(annotation, bytes):
                annotation = annotation.decode("utf-8")
            image_bytes = image.get("bytes") if isinstance(image, dict) else None
            yield (
                row_index,
                annotation if isinstance(annotation, str) else "",
                image_bytes if isinstance(image_bytes, bytes) else None,
            )
            row_index += 1


def get_snei_image(path: Path, target_row_index: int) -> tuple[str, bytes]:
    """Return one row's annotation and embedded image without loading the full dataset."""
    if target_row_index < 0:
        raise ValueError("row index must be non-negative")
    for row_index, annotation, image_bytes in iter_snei_records(path):
        if row_index == target_row_index:
            if image_bytes is None:
                raise ValueError(f"row {row_index}: SNEI record contains no embedded image")
            return annotation, image_bytes
    raise IndexError(f"SNEI Parquet file {path} has no row {target_row_index}")


def has_active_interaction(scene: Scene) -> bool:
    """Return whether SNEI marks at least one annotated person as interacting."""
    return any(_is_active_engagement(agent.engagement) for agent in scene.agents)


def parse_scene(annotation: str, row_index: int) -> Scene:
    """Parse SNEI's categorical relative positions without inferring metric coordinates."""
    try:
        record = json.loads(annotation)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError(f"row {row_index}: invalid ground_truth JSON: {error}") from error
    if not isinstance(record, dict):
        raise ValueError(f"row {row_index}: ground_truth must decode to a JSON object")

    agents_record = record.get("Agents")
    if not isinstance(agents_record, dict):
        agents_record = {}

    agents: list[Agent] = []
    for agent_id, agent_record in agents_record.items():
        if not isinstance(agent_record, dict) or not agent_id.startswith("Agent"):
            continue
        position = _read_relative_position(agent_record)
        count = _positive_int(agent_record.get("NumberOfPeople"), default=1)
        agent_type = _text(agent_record.get("Type"))
        raw_role = " ".join(
            (
                agent_type,
                _text(agent_record.get("Role")),
                _text(agent_record.get("Description")),
            )
        ).lower()
        role = "photographer" if any(
            marker in raw_role for marker in ("photographer", "camera operator", "taking a photo")
        ) else ("subject" if "subject" in raw_role else "")
        orientation = agent_record.get("Interaction Orientation")
        if not isinstance(orientation, dict):
            orientation = {}
        proximity_record = agent_record.get("ProximityToRobot")
        if not isinstance(proximity_record, dict):
            proximity_record = {}
        agents.append(
            Agent(
                agent_id=str(agent_id),
                position=None,
                proximity=_text(proximity_record.get("QualitativeDescriptors")),
                kind=agent_type,
                engagement=_text(orientation.get("Engagement Type")),
                people_count=count,
                role=role,
                relative_position=position,
            )
        )

    obstacles_record = record.get("Obstacles")
    obstacles: list[RelativePosition] = []
    if isinstance(obstacles_record, dict):
        for key, obstacle in obstacles_record.items():
            if not key.startswith("Obstacle") or not isinstance(obstacle, dict):
                continue
            relative_position = _read_relative_position(obstacle)
            if relative_position is not None:
                obstacles.append(relative_position)

    description = record.get("Description")
    if not isinstance(description, dict):
        description = {}
    context = record.get("Context")
    if not isinstance(context, dict):
        context = {}
    robot = record.get("Robot")
    if not isinstance(robot, dict):
        robot = {}

    sample_id = _text(record.get("custom_id")) or f"row-{row_index:05d}"
    return Scene(
        sample_id=sample_id,
        interaction_type=_text(record.get("Interaction_Type")),
        crowd_density=_text(context.get("Crowd Density")),
        perception=_text(description.get("Perception")),
        robot_intention=_text(robot.get("Action Intention")),
        agents=tuple(agents),
        obstacles=(),
        metadata={
            "row_index": row_index,
            "number_of_agents_annotated": _positive_int(
                agents_record.get("NumberOfAgents"), default=len(agents)
            ),
            "agents_section_missing": not isinstance(record.get("Agents"), dict),
            "spatial_representation": "qualitative_relative",
            "bearing_precedence": [
                "EgocentricSpatialTerms",
                "ClockPositions",
                "Cardinal",
                "Degree",
            ],
        },
        relative_obstacles=tuple(obstacles),
    )


def _read_relative_position(
    agent_or_obstacle: dict[str, Any],
) -> RelativePosition | None:
    position = agent_or_obstacle.get("PositionToRobot")
    if not isinstance(position, dict):
        proximity = agent_or_obstacle.get("ProximityToRobot")
        position = proximity.get("PositionToRobot") if isinstance(proximity, dict) else None
    if not isinstance(position, dict):
        return None

    cardinal = _text(position.get("Cardinal"))
    egocentric_terms = _text(position.get("EgocentricSpatialTerms"))
    clock_position = _text(position.get("ClockPositions"))
    degree_label = _text(position.get("Degree"))
    normalized_egocentric = re.sub(r"[^a-z]", "", egocentric_terms.lower())
    compact_cardinal = re.sub(r"[^a-z]", "", cardinal.lower())
    bearing_candidates: list[tuple[str, str]] = []
    if normalized_egocentric in _EGOCENTRIC_SECTORS:
        bearing_candidates.append(
            ("EgocentricSpatialTerms", _EGOCENTRIC_SECTORS[normalized_egocentric])
        )
    clock_match = re.search(r"\b(1[0-2]|[1-9])\b", clock_position)
    if clock_match:
        bearing_candidates.append(
            ("ClockPositions", _CLOCK_SECTORS[int(clock_match.group(1))])
        )
    if compact_cardinal in _CARDINAL_SECTORS:
        bearing_candidates.append(("Cardinal", _CARDINAL_SECTORS[compact_cardinal]))
    degree_match = re.search(r"-?\d+(?:\.\d+)?", degree_label)
    if degree_match:
        bearing_candidates.append(
            ("Degree", _degree_sector(float(degree_match.group())))
        )
    bearing_sector = bearing_candidates[0][1] if bearing_candidates else None
    if bearing_sector is None:
        return None

    range_text = ""
    descriptor = ""
    proximity = agent_or_obstacle.get("ProximityToRobot")
    if isinstance(proximity, dict):
        range_text = _text(
            proximity.get("DistanceRanges")
            or proximity.get("DistanceRanges(meters)")
        )
        descriptor = _text(proximity.get("QualitativeDescriptors"))
    distance_band = _distance_band(range_text, descriptor)
    source_fields = tuple(
        name
        for name, value in (
            ("EgocentricSpatialTerms", egocentric_terms),
            ("ClockPositions", clock_position),
            ("Cardinal", cardinal),
            ("Degree", degree_label),
        )
        if value
    )
    return RelativePosition(
        bearing_sector=bearing_sector,
        cardinal=cardinal,
        egocentric_terms=egocentric_terms,
        clock_position=clock_position,
        degree_label=degree_label,
        selected_bearing_source=bearing_candidates[0][0],
        bearing_conflict=len({sector for _, sector in bearing_candidates}) > 1,
        distance_range=range_text,
        distance_descriptor=descriptor,
        distance_band=distance_band,
        source_fields=source_fields,
    )


def _degree_sector(degrees: float) -> str:
    sectors = (
        "front",
        "front_right",
        "right",
        "rear_right",
        "rear",
        "rear_left",
        "left",
        "front_left",
    )
    normalized = degrees % 360
    return sectors[int((normalized + 22.5) // 45) % len(sectors)]


def _distance_band(range_text: str, descriptor: str) -> str:
    normalized = range_text.strip().lower().replace(" ", "")
    numbers = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", normalized)]
    if numbers:
        if normalized.startswith(">"):
            lo, hi = numbers[0], float("inf")
        elif normalized.startswith("<"):
            lo, hi = 0.0, numbers[0]
        elif len(numbers) == 2:
            lo, hi = numbers
        elif len(numbers) == 1:
            lo = hi = numbers[0]
        else:
            return "unknown"
        if lo > hi:
            return "unknown"
        if hi <= 1.5:
            return "near"
        if lo >= 1.5 and hi <= 3.0:
            return "medium"
        if lo >= 3.0:
            return "far"
        return "unknown"
    return {"close": "near", "near": "near", "medium": "medium", "far": "far"}.get(
        descriptor.strip().lower(), "unknown"
    )


def _positive_int(value: object, default: int) -> int:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _is_active_engagement(label: str) -> bool:
    return engagement_state(label) is True


def engagement_state(label: str) -> bool | None:
    normalized = " ".join(label.strip().lower().split()).split(" (")[0]
    if normalized in {"not engaging", "not engaged", "no interaction", "none", "independent"}:
        return False
    if normalized in {"engaging", "engaged", "conversation", "conversing", "interacting", "group activity", "side-by-side conversation", "group interaction", "photographing", "being photographed"}:
        return True
    return None
