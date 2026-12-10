from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ads_nav import __version__
from ads_nav.controlled import run_controlled_benchmark
from ads_nav.dataset import (
    DATASET_ID,
    DATASET_REVISION,
    download_dataset,
    iter_ground_truth,
    parse_scene,
)
from ads_nav.grounding import (
    DEFAULT_REQUIREMENT_LIBRARY,
    infer_requirements,
    load_requirement_library,
)
from ads_nav.metrics import classification_metrics, canonical_reference
from ads_nav.planning import action_class, assess_path, choose_path, default_paths
from ads_nav.types import PathAssessment, SceneResult


METHODS = ("geometry", "proxemics", "proposed")


def run_experiment(
    config: str,
    output_dir: Path,
    data_dir: Path,
    revision: str = DATASET_REVISION,
    parquet_path: Path | None = None,
    limit: int | None = None,
    requirement_library: Path | None = None,
) -> dict[str, Any]:
    if parquet_path is None:
        parquet_path = download_dataset(config, data_dir, revision)
    if not parquet_path.is_file():
        raise FileNotFoundError(f"SNEI Parquet file not found: {parquet_path}")
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be a positive integer")

    output_dir.mkdir(parents=True, exist_ok=True)
    scenes = []
    invalid_rows: list[dict[str, object]] = []
    for row_index, annotation in iter_ground_truth(parquet_path):
        if limit is not None and row_index >= limit:
            break
        try:
            scenes.append(parse_scene(annotation, row_index))
        except ValueError as error:
            invalid_rows.append({"row_index": row_index, "error": str(error)})

    if not scenes:
        raise ValueError(f"No valid SNEI annotations found in {parquet_path}")

    results = [
        _evaluate_scene(scene, requirement_library=requirement_library)
        for scene in scenes
    ]
    metrics = _aggregate(results, invalid_rows)
    controlled = run_controlled_benchmark()
    _write_results(output_dir, results, metrics, controlled, invalid_rows)

    manifest = {
        "project_version": __version__,
        "dataset_id": DATASET_ID,
        "dataset_config": config,
        "dataset_revision": revision,
        "dataset_file": str(parquet_path.resolve()),
        "dataset_sha256": _sha256_file(parquet_path),
        "social_requirement_library": _library_manifest(requirement_library),
        "parquet_rows": pq.ParquetFile(parquet_path).metadata.num_rows,
        "processed_rows": len(scenes),
        "invalid_annotation_rows": len(invalid_rows),
        "is_limited_run": limit is not None,
        "limit": limit,
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "interpretation": (
            "Deterministic rules use structured SNEI annotations; images are not processed "
            "and no VLM or learned model is used."
        ),
    }
    _write_json(output_dir / "manifest.json", manifest)
    report_path = output_dir / "report.md"
    _write_report(report_path, metrics, controlled, manifest)
    return {
        "metrics": metrics,
        "controlled": controlled,
        "manifest": manifest,
        "output_dir": str(output_dir.resolve()),
        "report": str(report_path.resolve()),
    }


def _evaluate_scene(
    scene: Any, requirement_library: Path | None = None
) -> SceneResult:
    requirements = infer_requirements(scene, library_path=requirement_library)
    paths = default_paths(
        relative=scene.metadata.get("spatial_representation") == "qualitative_relative"
    )
    assessments = {
        method: tuple(assess_path(scene, path, requirements, method) for path in paths)
        for method in METHODS
    }
    choices = {
        method: choose_path(assessments[method])
        for method in METHODS
    }
    return SceneResult(
        scene=scene,
        requirements=requirements,
        geometry_choice=choices["geometry"],
        proxemics_choice=choices["proxemics"],
        proposed_choice=choices["proposed"],
        path_assessments=assessments,
        target_intention=canonical_reference(scene.robot_intention),
        metadata=dict(scene.metadata),
    )


def _library_manifest(path: Path | None) -> dict[str, str]:
    library_path = path or DEFAULT_REQUIREMENT_LIBRARY
    library = load_requirement_library(library_path)
    return {
        "library_id": library["library_id"],
        "library_version": library["library_version"],
        "config_file": str(library_path.resolve()),
        "sha256": _sha256_file(library_path),
    }


def _aggregate(
    results: list[SceneResult], invalid_rows: list[dict[str, object]]
) -> dict[str, Any]:
    references = [result.target_intention for result in results]
    method_metrics = {}
    for method, choice_field in (
        ("geometry", "geometry_choice"),
        ("proxemics", "proxemics_choice"),
        ("proposed", "proposed_choice"),
    ):
        predictions = [
            action_class(getattr(result, choice_field)) for result in results
        ]
        method_metrics[method] = classification_metrics(predictions, references)

    requirement_counts: dict[str, int] = {}
    action_labels: dict[str, int] = {}
    for result in results:
        for requirement in result.requirements:
            requirement_counts[requirement.kind] = requirement_counts.get(requirement.kind, 0) + 1
        raw_intention = result.scene.robot_intention or "(missing)"
        action_labels[raw_intention] = action_labels.get(raw_intention, 0) + 1

    proposed_relative_conflict = 0
    proposed_wait = 0
    selected_route_effort = []
    acceptance_counts = {method: {"accepted": 0, "total": 0} for method in METHODS}
    for result in results:
        if result.proposed_choice == "wait":
            proposed_wait += 1
        else:
            selected = _find_selected_assessment(result, "proposed")
            if selected is not None:
                proposed_relative_conflict += selected.relative_conflict
                selected_route_effort.append(selected.path.length)
        for method in METHODS:
            for assessment in result.path_assessments[method]:
                acceptance_counts[method]["total"] += 1
                acceptance_counts[method]["accepted"] += assessment.accepted

    total = len(results)
    return {
        "valid_scenes": total,
        "invalid_annotations": len(invalid_rows),
        "scene_count_with_agents": sum(bool(result.scene.agents) for result in results),
        "scene_count_without_agents": sum(not result.scene.agents for result in results),
        "scene_count_missing_agents_section": sum(
            bool(result.metadata.get("agents_section_missing")) for result in results
        ),
        "interaction_type_distribution": _counts(
            result.scene.interaction_type or "(missing)" for result in results
        ),
        "raw_robot_intention_distribution": action_labels,
        "grounded_requirement_counts": requirement_counts,
        "mapped_action_examples": method_metrics["proposed"]["mapped_examples"],
        "method_action_intention_metrics": method_metrics,
        "candidate_acceptance_rates": {
            method: {
                **counts,
                "rate": counts["accepted"] / counts["total"] if counts["total"] else 0.0,
            }
            for method, counts in acceptance_counts.items()
        },
        "proposed_planner": {
            "wait_rate": proposed_wait / total if total else 0.0,
            "possible_relative_occupancy_conflict_rate_when_moving": (
                proposed_relative_conflict / (total - proposed_wait)
                if total > proposed_wait
                else None
            ),
            "physical_clearance_measured": False,
            "mean_selected_route_effort": (
                sum(selected_route_effort) / len(selected_route_effort)
                if selected_route_effort
                else None
            ),
        },
        "scoring_note": (
            "Action-intention labels are mapped to straight/bypass/wait; unmapped labels are "
            "excluded from that metric. These are corpus-level descriptive metrics, not a "
            "held-out learned-model result."
        ),
    }


def _find_selected_assessment(result: SceneResult, method: str) -> PathAssessment | None:
    choice = getattr(result, f"{method}_choice")
    if choice == "wait":
        return None
    assessments = result.path_assessments[method]
    return next(
        (
            assessment
            for assessment in assessments
            if assessment.path.name == choice
        ),
        None,
    )


def _write_results(
    output_dir: Path,
    results: list[SceneResult],
    metrics: dict[str, Any],
    controlled: dict[str, Any],
    invalid_rows: list[dict[str, object]],
) -> None:
    _write_json(output_dir / "metrics.json", metrics)
    _write_json(output_dir / "controlled_benchmark.json", controlled)
    with (output_dir / "scene_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "row_index",
                "sample_id",
                "interaction_type",
                "crowd_density",
                "agent_count",
                "active_interaction_count",
                "requirements",
                "ground_truth_intention",
                "mapped_ground_truth",
                "geometry_choice",
                "proxemics_choice",
                "proposed_choice",
                "geometry_accepted_candidates",
                "proxemics_accepted_candidates",
                "proposed_accepted_candidates",
            ),
        )
        writer.writeheader()
        for result in results:
            scene = result.scene
            active_count = sum(
                bool(agent.engagement)
                and "not engaging" not in agent.engagement.lower()
                for agent in scene.agents
            )
            writer.writerow(
                {
                    "row_index": result.metadata.get("row_index"),
                    "sample_id": scene.sample_id,
                    "interaction_type": scene.interaction_type,
                    "crowd_density": scene.crowd_density,
                    "agent_count": len(scene.agents),
                    "active_interaction_count": active_count,
                    "requirements": "|".join(
                        sorted({requirement.kind for requirement in result.requirements})
                    ),
                    "ground_truth_intention": scene.robot_intention,
                    "mapped_ground_truth": result.target_intention or "",
                    "geometry_choice": result.geometry_choice,
                    "proxemics_choice": result.proxemics_choice,
                    "proposed_choice": result.proposed_choice,
                    "geometry_accepted_candidates": _accepted_names(
                        result.path_assessments["geometry"]
                    ),
                    "proxemics_accepted_candidates": _accepted_names(
                        result.path_assessments["proxemics"]
                    ),
                    "proposed_accepted_candidates": _accepted_names(
                        result.path_assessments["proposed"]
                    ),
                }
            )

    if invalid_rows:
        with (output_dir / "invalid_annotations.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=("row_index", "error"))
            writer.writeheader()
            writer.writerows(invalid_rows)


def _accepted_names(assessments: tuple[PathAssessment, ...]) -> str:
    return "|".join(assessment.path.name for assessment in assessments if assessment.accepted)


def _counts(values: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _write_json(path: Path, contents: Any) -> None:
    path.write_text(json.dumps(contents, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_report(
    path: Path,
    metrics: dict[str, Any],
    controlled: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    action_metrics = metrics["method_action_intention_metrics"]
    method_lines = [
        "| Method | Accuracy | Macro-F1 | Mapped examples |",
        "|---|---:|---:|---:|",
    ]
    for method in ("geometry", "proxemics", "proposed"):
        values = action_metrics[method]
        accuracy = values["accuracy"]
        formatted_accuracy = "n/a" if accuracy is None else f"{accuracy:.3f}"
        method_lines.append(
            f"| {method} | {formatted_accuracy} | {values['macro_f1']:.3f} "
            f"| {values['mapped_examples']} |"
        )

    lines = [
        "# SNEI social navigation experiment",
        "",
        f"- Dataset: `{manifest['dataset_id']}` / `{manifest['dataset_config']}`",
        f"- Revision: `{manifest['dataset_revision']}`",
        f"- Parquet rows: {manifest['parquet_rows']}",
        f"- Valid parsed scenes: {metrics['valid_scenes']}",
        f"- Invalid JSON rows skipped: {metrics['invalid_annotations']}",
        f"- Run: `{manifest['evaluation_timestamp_utc']}`",
        "",
        "## SNEI action-intention comparison",
        "",
        *method_lines,
        "",
        metrics["scoring_note"],
        "",
        "The action-intention classes are a coarse post-hoc mapping of SNEI annotations. "
        "This is a deterministic, corpus-level comparison, not a train/test estimate, "
        "human trajectory judgment, or VLM result.",
        "",
        "On this coarse action mapping, the explicit-rule planner scores below both "
        "geometry-only and proxemics baselines in macro-F1. This run therefore does not "
        "support a claim that explicit rules improve action-intention prediction.",
        "",
        "## Candidate-path diagnostics",
        "",
        "| Method | Accepted candidate paths |",
        "|---|---:|",
    ]
    for method in ("geometry", "proxemics", "proposed"):
        values = metrics["candidate_acceptance_rates"][method]
        lines.append(
            f"| {method} | {values['accepted']}/{values['total']} "
            f"({values['rate']:.1%}) |"
        )
    lines.extend(
        [
            "",
            f"- Proposed planner wait rate: {metrics['proposed_planner']['wait_rate']:.1%}",
            f"- Proposed possible relative-occupancy conflicts when moving: "
            f"{_format_rate(metrics['proposed_planner']['possible_relative_occupancy_conflict_rate_when_moving'])}",
            "- Physical clearance is not measured by SNEI's categorical annotations.",
            f"- Mean selected symbolic route effort: "
            f"{_format_optional(metrics['proposed_planner']['mean_selected_route_effort'])}",
            "",
            "These diagnostics use a qualitative relative-sector abstraction and are "
            "not physical collision measurements or labels supplied by SNEI.",
            "",
            "The planner rejects candidates that overlap its own symbolic constraints and "
            "otherwise waits. This is by construction, not an independent safety or "
            "social-compliance measurement.",
            "",
            "## Controlled matched-scene check",
            "",
            controlled["label_source"] + ".",
            "",
            "| Method | Accuracy | Precision | Recall | F1 | Cases |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for method in ("geometry", "proposed"):
        values = controlled[f"{method}_vs_expected"]
        lines.append(
            f"| {method} | {values['accuracy']:.3f} | {values['precision']:.3f} "
            f"| {values['recall']:.3f} | {values['f1']:.3f} | {values['support']} |"
        )
    lines.extend(
        [
            "",
            "This small test checks whether matched geometry receives different decisions "
            "when the encoded social interaction changes, and whether a protected camera "
            "viewing cone is detected. It is an implementation check, not an independent "
            "benchmark or evidence of human preference.",
            "",
            "## Scope and limitations",
            "",
            "- Uses the structured `ground_truth` annotations; the image pixels are not processed.",
            "- No VLM, trained model, human ratings, or SNEI path labels are used.",
            "- Agent coordinates are reconstructed from coarse direction/distance annotations; "
            "distances use interval midpoints and are approximate.",
            "- Candidate trajectories are three fixed, sampled paths; they are not generated "
            "by a robot motion planner.",
            "- SNEI has a single `train` split per config. The action comparison is descriptive "
            "over the selected config, not an official held-out test.",
            "- The `default` and `batch2` configs are kept separate and are never concatenated.",
            "",
            "## Reproducibility",
            "",
            f"- Parquet SHA-256: `{manifest['dataset_sha256']}`",
            "- Code version: " + f"`{manifest['project_version']}`",
            "- Full rerun: `ads-social-nav run --config "
            + f"{manifest['dataset_config']}`",
            "- See the top-level README for environment setup, file interfaces, and evaluation details.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"
