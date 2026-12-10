from __future__ import annotations

import csv
from datetime import datetime, timezone
from dataclasses import replace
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
    has_active_interaction,
    iter_snei_records,
    parse_scene,
)
from ads_nav.experiment import _evaluate_scene
from ads_nav.grounding import (
    DEFAULT_REQUIREMENT_LIBRARY,
    describe_relative_grounding,
    infer_requirements,
    load_requirement_library,
)
from ads_nav.metrics import (
    canonical_action_basic,
    canonical_reference,
    classification_metrics,
)
from ads_nav.profile import NavigationProfile
from ads_nav.planning import (
    action_class,
    assess_path,
    choose_path,
    choose_risk_aware_path,
    default_paths,
    measure_requirement_path,
    path_scene_clearances,
    score_risk_aware_paths,
)
from ads_nav.types import Scene
from ads_nav.vision import (
    MODEL_ID,
    MODEL_REVISION,
    LocalSocialNavigationVLM,
)


def run_local_vlm_experiment(
    config: str,
    output_dir: Path,
    data_dir: Path,
    revision: str = DATASET_REVISION,
    parquet_path: Path | None = None,
    limit: int | None = None,
    model_id: str = MODEL_ID,
    model_revision: str = MODEL_REVISION,
    offline: bool = False,
    profile: NavigationProfile | None = None,
    requirement_library: Path | None = None,
    model_path: Path | None = None,
) -> dict[str, Any]:
    if parquet_path is None:
        parquet_path = download_dataset(config, data_dir, revision)
    if not parquet_path.is_file():
        raise FileNotFoundError(f"SNEI Parquet file not found: {parquet_path}")
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be a positive integer")

    output_dir.mkdir(parents=True, exist_ok=True)
    profile = profile or NavigationProfile()
    library_path = requirement_library or DEFAULT_REQUIREMENT_LIBRARY
    library_manifest = _requirement_library_manifest(library_path)
    dataset_digest = _sha256_file(parquet_path)
    runner = LocalSocialNavigationVLM(
        model_id=model_id,
        revision=model_revision,
        offline=offline,
        model_path=model_path,
    )
    cache_key = hashlib.sha256(
        json.dumps(
            {
                "dataset_sha256": dataset_digest,
                "model_id": model_id,
                "model_revision": model_revision,
                "schema_version": 5,
                "vision_source_sha256": _sha256_file(Path(__file__).parent / "vision.py"),
                "context_prompt": __import__("ads_nav.vision", fromlist=["STRUCTURED_PROMPT"]).STRUCTURED_PROMPT,
                "model_source": runner.model_source,
                "generation": {"do_sample": False, "context_max_tokens": 512},
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    cache_path = output_dir / "vlm_cache.jsonl"
    cached_predictions = _read_prediction_cache(cache_path, cache_key)

    total_rows = pq.ParquetFile(parquet_path).metadata.num_rows
    print(
        f"Running {model_id} locally on {runner.device} ({runner.dtype}); "
        f"{total_rows} SNEI rows available.",
        flush=True,
    )
    results: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, object]] = []
    limit_reached = False
    with cache_path.open("a", encoding="utf-8") as cache_file:
        for row_index, annotation, image_bytes in iter_snei_records(parquet_path):
            if limit is not None and row_index >= limit:
                limit_reached = True
                break
            try:
                scene = parse_scene(annotation, row_index)
            except ValueError as error:
                invalid_rows.append({"row_index": row_index, "error": str(error)})
                continue
            if image_bytes is None:
                raise ValueError(f"row {row_index}: SNEI record contains no embedded image")

            prediction = cached_predictions.get(row_index)
            if prediction is None:
                prediction = runner.predict(image_bytes)
                prediction["context"] = runner.predict_context(image_bytes, [
                    {"agent_id": a.agent_id, "people_count": a.people_count,
                     "position": (a.relative_position.bearing_sector if a.relative_position else None)}
                    for a in scene.agents
                ])
                cache_file.write(
                    json.dumps(
                        {
                            "cache_key": cache_key,
                            "row_index": row_index,
                            "sample_id": scene.sample_id,
                            "prediction": prediction,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                cache_file.flush()
                cached_predictions[row_index] = prediction

            source_ground_truth = json.loads(annotation)
            image_digest = hashlib.sha256(image_bytes).hexdigest()
            results.append(
                _evaluate_vlm_scene(
                    scene,
                    prediction,
                    source_ground_truth,
                    image_digest,
                    profile,
                    config,
                    library_path,
                )
            )
            if (row_index + 1) % 25 == 0:
                print(f"Processed {row_index + 1}/{total_rows} SNEI rows.", flush=True)

    if not results:
        raise ValueError(f"No valid SNEI annotations found in {parquet_path}")

    duplicate_summary = _mark_evaluation_examples(results)
    metrics = _aggregate(results, invalid_rows)
    metrics["duplicate_image_handling"] = duplicate_summary
    controlled = run_controlled_benchmark()
    _write_results(
        output_dir, results, metrics, controlled, invalid_rows, profile
    )
    manifest = {
        "project_version": __version__,
        "dataset_id": DATASET_ID,
        "dataset_config": config,
        "dataset_revision": revision,
        "dataset_file": str(parquet_path.resolve()),
        "dataset_sha256": dataset_digest,
        "parquet_rows": pq.ParquetFile(parquet_path).metadata.num_rows,
        "processed_rows": len(results),
        "evaluation_rows": metrics["valid_scenes"],
        "duplicate_image_handling": duplicate_summary,
        "invalid_annotation_rows": len(invalid_rows),
        "is_limited_run": limit is not None and limit_reached,
        "limit": limit,
        "model_id": model_id,
        "model_revision": model_revision,
        "model_source": runner.model_source,
        "model_path": runner.model_path,
        "model_snapshot_path": runner.model_snapshot_path,
        "model_license": "Apache-2.0",
        "inference_mode": "local Transformers inference; no hosted inference API",
        "device": str(runner.device),
        "dtype": str(runner.dtype),
        "offline_requested": offline,
        "cache_file": str(cache_path.resolve()),
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "training": "No fine-tuning or training; pretrained weights used as published.",
        "navigation_profile": profile.to_dict(),
        "social_requirement_library": library_manifest,
        "dataset_split_note": (
            "The SNEI Hub card provides a train split only. Reported intention metrics "
            "are descriptive on unique, non-conflicting images; they are not held-out "
            "test scores."
        ),
        "grounding_note": (
            "The VLM predicts scene interaction from image pixels. SNEI categorical "
            "bearing sectors and distance bands ground candidate routes; no metric "
            "coordinates or physical clearances are inferred. VLM-mode participant "
            "selection requires explicit structured associations, not scene level pair expansion."
        ),
    }
    _write_json(output_dir / "model_metrics.json", metrics)
    _write_json(output_dir / "controlled_benchmark.json", controlled)
    _write_json(output_dir / "model_run.json", manifest)
    report_path = output_dir / "report.md"
    _write_report(report_path, metrics, controlled, manifest)
    return {
        "metrics": metrics,
        "manifest": manifest,
        "output_dir": str(output_dir.resolve()),
        "report": str(report_path.resolve()),
    }


def _read_prediction_cache(path: Path, cache_key: str) -> dict[int, dict[str, Any]]:
    if not path.exists():
        path.write_text(
            json.dumps({"type": "header", "cache_key": cache_key}) + "\n",
            encoding="utf-8",
        )
        return {}

    predictions: dict[int, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as cache_file:
        header_line = cache_file.readline()
        try:
            header = json.loads(header_line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid VLM cache header in {path}") from error
        if header.get("cache_key") != cache_key:
            raise ValueError(
                f"VLM cache {path} belongs to a different dataset/model revision. "
                "Choose a new --output-dir or remove this specific cache file."
            )
        for line_number, line in enumerate(cache_file, start=2):
            try:
                record = json.loads(line)
                row_index = int(record["row_index"])
                prediction = record["prediction"]
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid VLM cache record at {path}:{line_number}") from error
            if record.get("cache_key") != cache_key or not isinstance(prediction, dict):
                raise ValueError(f"VLM cache record mismatch at {path}:{line_number}")
            predictions[row_index] = prediction
    return predictions


def _evaluate_vlm_scene(
    scene: Scene,
    prediction: dict[str, Any],
    source_ground_truth: dict[str, Any],
    image_digest: str,
    profile: NavigationProfile,
    dataset_config: str,
    library_path: Path | None = None,
) -> dict[str, Any]:
    library_path = library_path or DEFAULT_REQUIREMENT_LIBRARY
    library = load_requirement_library(library_path)
    scene = replace(scene, metadata={**scene.metadata, "interactions": prediction.get("context", {}).get("interactions", [])})
    baseline = _evaluate_scene(scene, requirement_library=library_path)
    requirements = infer_requirements(
        scene,
        active_interaction=prediction.get("context", {}).get("active_group", prediction["active_group"]) is not False,
        profile=profile,
        library_path=library_path,
        interactions=prediction.get("context", {}).get("interactions", []),
    )
    paths = default_paths(relative=True)
    assessments = tuple(
        assess_path(scene, path, requirements, "proposed") for path in paths
    )
    proposed_choice = choose_path(assessments)
    risk_aware_choice = choose_risk_aware_path(
        scene,
        paths,
        requirements,
        prediction["direct_path_choice"],
        profile,
    )
    risk_aware_path_scores = score_risk_aware_paths(
        scene,
        paths,
        requirements,
        prediction["direct_path_choice"],
        profile,
    )
    risk_aware_assessment = None
    if risk_aware_choice != "wait":
        risk_aware_assessment = next(
            assess_path(scene, path, requirements, "proposed")
            for path in paths
            if path.name == risk_aware_choice
        )
    return {
        "scene": scene,
        "dataset_config": dataset_config,
        "source_ground_truth": source_ground_truth,
        "image_sha256": image_digest,
        "prediction": prediction,
        "requirements": requirements,
        "social_requirement_library": {
            "library_id": library["library_id"],
            "library_version": library["library_version"],
            "config_file": str(library_path.resolve()),
        },
        "assessments": assessments,
        "baseline": baseline,
        "proposed_choice": proposed_choice,
        "risk_aware_choice": risk_aware_choice,
        "risk_aware_assessment": risk_aware_assessment,
        "risk_aware_path_scores": risk_aware_path_scores,
        "active_interaction_target": (
            has_active_interaction(scene) if scene.agents else None
        ),
        "target_intention": canonical_reference(scene.robot_intention),
        "target_action_basic": canonical_action_basic(
            _raw_action_basic(source_ground_truth) or ""
        ),
        "evaluation_included": True,
        "evaluation_exclusion_reason": None,
        "duplicate_of_row_index": None,
    }


def _mark_evaluation_examples(results: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        groups.setdefault(result["image_sha256"], []).append(result)

    excluded_duplicates = 0
    conflicting_groups: list[dict[str, Any]] = []
    for image_digest, group in groups.items():
        if len(group) < 2:
            continue
        fingerprints = {
            json.dumps(item["source_ground_truth"], sort_keys=True, separators=(",", ":"))
            for item in group
        }
        if len(fingerprints) > 1:
            for result in group:
                result["evaluation_included"] = False
                result["evaluation_exclusion_reason"] = (
                    "same_image_has_conflicting_ground_truth_annotations"
                )
            conflicting_groups.append(
                {
                    "image_sha256": image_digest,
                    "row_indices": [
                        item["scene"].metadata["row_index"] for item in group
                    ],
                }
            )
            continue

        representative = min(
            group, key=lambda item: int(item["scene"].metadata["row_index"])
        )
        for result in group:
            if result is representative:
                continue
            result["evaluation_included"] = False
            result["evaluation_exclusion_reason"] = (
                "duplicate_image_and_annotation"
            )
            result["duplicate_of_row_index"] = int(
                representative["scene"].metadata["row_index"]
            )
            excluded_duplicates += 1

    return {
        "unique_image_groups": len(groups),
        "exact_duplicate_rows_excluded": excluded_duplicates,
        "conflicting_image_groups_excluded": len(conflicting_groups),
        "conflicting_groups": conflicting_groups,
    }


def _aggregate(
    results: list[dict[str, Any]], invalid_rows: list[dict[str, object]]
) -> dict[str, Any]:
    evaluated_results = [
        result for result in results if result["evaluation_included"]
    ]
    if not evaluated_results:
        raise ValueError("No unique, non-conflicting SNEI images available for evaluation")

    references = [result["target_intention"] for result in evaluated_results]
    method_choices = {
        "geometry": [
            result["baseline"].geometry_choice for result in evaluated_results
        ],
        "proxemics": [
            result["baseline"].proxemics_choice for result in evaluated_results
        ],
        "direct_vlm": [
            result["prediction"]["direct_path_choice"] for result in evaluated_results
        ],
        "explicit_requirement_vlm": [
            result["proposed_choice"] for result in evaluated_results
        ],
        "risk_aware_vlm": [
            result["risk_aware_choice"] for result in evaluated_results
        ],
    }
    action_metrics = {
        method: classification_metrics(
            [action_class(choice) for choice in choices], references
        )
        for method, choices in method_choices.items()
    }
    action_basic_metrics = {
        method: classification_metrics(
            [action_class(choice) for choice in choices],
            [result["target_action_basic"] for result in evaluated_results],
        )
        for method, choices in method_choices.items()
    }

    interaction_pairs = [
        (result["prediction"]["active_group"], result["active_interaction_target"])
        for result in evaluated_results
        if result["active_interaction_target"] is not None
    ]
    interaction_metrics = _binary_metrics(interaction_pairs)

    requirement_counts: dict[str, int] = {}
    route_violations = {
        "direct_vlm": {"relative": 0, "total": 0},
        "explicit_requirement_vlm": {"relative": 0, "social": 0, "total": 0},
        "risk_aware_vlm": {"relative": 0, "social": 0, "total": 0},
    }
    for result in evaluated_results:
        for requirement in result["requirements"]:
            requirement_counts[requirement.kind] = (
                requirement_counts.get(requirement.kind, 0) + 1
            )
        direct_name = result["prediction"]["direct_path_choice"]
        if direct_name != "wait":
            direct_path = next(
                path for path in default_paths(relative=True) if path.name == direct_name
            )
            direct_assessment = assess_path(
                result["scene"], direct_path, (), "geometry"
            )
            route_violations["direct_vlm"]["total"] += 1
            route_violations["direct_vlm"]["relative"] += (
                direct_assessment.relative_conflict
            )
        proposed_name = result["proposed_choice"]
        if proposed_name != "wait":
            proposed_assessment = next(
                assessment
                for assessment in result["assessments"]
                if assessment.path.name == proposed_name
            )
            route_violations["explicit_requirement_vlm"]["total"] += 1
            route_violations["explicit_requirement_vlm"]["relative"] += (
                proposed_assessment.relative_conflict
            )
            route_violations["explicit_requirement_vlm"]["social"] += bool(
                _social_violation_ids(proposed_assessment.violation_ids)
            )
        risk_assessment = result["risk_aware_assessment"]
        if risk_assessment is not None:
            route_violations["risk_aware_vlm"]["total"] += 1
            route_violations["risk_aware_vlm"]["relative"] += (
                risk_assessment.relative_conflict
            )
            route_violations["risk_aware_vlm"]["social"] += bool(
                _social_violation_ids(risk_assessment.violation_ids)
            )

    return {
        "valid_scenes": len(evaluated_results),
        "processed_scenes": len(results),
        "excluded_scenes": len(results) - len(evaluated_results),
        "invalid_annotations": len(invalid_rows),
        "interaction_recognition": interaction_metrics,
        "method_action_intention_metrics": action_metrics,
        "method_action_basic_metrics": action_basic_metrics,
        "grounded_requirement_counts": requirement_counts,
        "direct_vlm_choice_distribution": _counts(method_choices["direct_vlm"]),
        "explicit_requirement_vlm_choice_distribution": _counts(
            method_choices["explicit_requirement_vlm"]
        ),
        "risk_aware_vlm_choice_distribution": _counts(
            method_choices["risk_aware_vlm"]
        ),
        "moving_route_violation_rates": {
            method: {
                "moving_routes": values["total"],
                "possible_relative_occupancy_conflicts": values["relative"],
                "possible_relative_occupancy_conflict_rate": (
                    values["relative"] / values["total"] if values["total"] else None
                ),
                "physical_clearance_measured": False,
                **(
                    {
                        "predicted_social_violations": values["social"],
                        "predicted_social_violation_rate": (
                            values["social"] / values["total"]
                            if values["total"]
                            else None
                        ),
                    }
                    if "social" in values
                    else {}
                ),
            }
            for method, values in route_violations.items()
        },
        "scoring_note": (
            "Action intention is coarsely mapped to straight/bypass/wait and is a proxy, "
            "not a human path-appropriateness label. SNEI positions/obstacles/proximity/"
            "group-count annotations ground a qualitative relative-sector verifier; "
            "there are no inferred metric coordinates or measured physical clearances. "
            "The VLM receives images and fixed prompts only. Both intention and coarse "
            "Action.Basic comparisons are descriptive on the available train split."
        ),
    }


def _social_violation_ids(violation_ids: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        item
        for item in violation_ids
        if not item.startswith(("possible_relative_occupancy:", "proxemics:"))
    )


def _binary_metrics(
    pairs: list[tuple[bool, bool]]
) -> dict[str, Any]:
    true_positive = sum(predicted and target for predicted, target in pairs)
    true_negative = sum(not predicted and not target for predicted, target in pairs)
    false_positive = sum(predicted and not target for predicted, target in pairs)
    false_negative = sum(not predicted and target for predicted, target in pairs)
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    return {
        "annotated_scenes": len(pairs),
        "accuracy": (
            (true_positive + true_negative) / len(pairs) if pairs else None
        ),
        "precision": precision,
        "recall": recall,
        "f1": (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        ),
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }


def _write_results(
    output_dir: Path,
    results: list[dict[str, Any]],
    metrics: dict[str, Any],
    controlled: dict[str, Any],
    invalid_rows: list[dict[str, object]],
    profile: NavigationProfile,
) -> None:
    _write_json(output_dir / "model_metrics.json", metrics)
    _write_json(output_dir / "controlled_benchmark.json", controlled)
    prediction_dir = output_dir / "predictions"
    method_metrics_dir = output_dir / "method_metrics"
    prediction_dir.mkdir(exist_ok=True)
    method_metrics_dir.mkdir(exist_ok=True)
    method_names = (
        "geometry",
        "proxemics",
        "direct_vlm",
        "explicit_requirement_vlm",
        "risk_aware_vlm",
    )
    for method in method_names:
        with (prediction_dir / f"{method}.jsonl").open(
            "w", encoding="utf-8"
        ) as prediction_file:
            for result in results:
                record = _method_prediction_record(result, method, profile)
                prediction_file.write(
                    json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                )
        _write_json(
            method_metrics_dir / f"{method}.json",
            {
                "method": method,
                "metric_definition": (
                    "Unique-image agreement with two coarse SNEI reference mappings; "
                    "neither is route-preference ground truth."
                ),
                "metrics_by_reference": {
                    "action_intention": metrics["method_action_intention_metrics"][method],
                    "action_basic": metrics["method_action_basic_metrics"][method],
                },
            },
        )

    fieldnames = (
        "row_index",
        "sample_id",
        "interaction_type",
        "annotated_agent_count",
        "annotated_active_interaction",
        "vlm_scene_interaction",
        "vlm_active_group",
        "vlm_interaction_response",
        "vlm_route_response",
        "gt_robot_intention",
        "mapped_gt_intention",
        "geometry_choice",
        "proxemics_choice",
        "direct_vlm_choice",
        "explicit_requirement_vlm_choice",
        "risk_aware_vlm_choice",
        "grounded_requirements",
        "evaluation_included",
        "evaluation_exclusion_reason",
        "duplicate_of_row_index",
    )
    with (output_dir / "model_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            scene: Scene = result["scene"]
            writer.writerow(
                {
                    "row_index": scene.metadata.get("row_index"),
                    "sample_id": scene.sample_id,
                    "interaction_type": scene.interaction_type,
                    "annotated_agent_count": len(scene.agents),
                    "annotated_active_interaction": result[
                        "active_interaction_target"
                    ],
                    "vlm_scene_interaction": result["prediction"][
                        "scene_interaction"
                    ],
                    "vlm_active_group": result["prediction"]["active_group"],
                    "vlm_interaction_response": result["prediction"][
                        "active_group_response"
                    ],
                    "vlm_route_response": result["prediction"][
                        "direct_path_response"
                    ],
                    "gt_robot_intention": scene.robot_intention,
                    "mapped_gt_intention": result["target_intention"] or "",
                    "geometry_choice": result["baseline"].geometry_choice,
                    "proxemics_choice": result["baseline"].proxemics_choice,
                    "direct_vlm_choice": result["prediction"][
                        "direct_path_choice"
                    ],
                    "explicit_requirement_vlm_choice": result[
                        "proposed_choice"
                    ],
                    "risk_aware_vlm_choice": result["risk_aware_choice"],
                    "grounded_requirements": "|".join(
                        requirement.requirement_id
                        for requirement in result["requirements"]
                    ),
                    "evaluation_included": result["evaluation_included"],
                    "evaluation_exclusion_reason": result[
                        "evaluation_exclusion_reason"
                    ]
                    or "",
                    "duplicate_of_row_index": result["duplicate_of_row_index"]
                    if result["duplicate_of_row_index"] is not None
                    else "",
                }
            )
    if invalid_rows:
        with (output_dir / "invalid_annotations.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=("row_index", "error"))
            writer.writeheader()
            writer.writerows(invalid_rows)


def _method_prediction_record(
    result: dict[str, Any], method: str, profile: NavigationProfile
) -> dict[str, Any]:
    scene: Scene = result["scene"]
    relative = scene.metadata.get("spatial_representation") == "qualitative_relative"
    if method == "geometry":
        choice = result["baseline"].geometry_choice
        assessments = result["baseline"].path_assessments["geometry"]
        inputs = [
            "SNEI ground_truth.Agents relative position sectors and distance bands",
            "SNEI ground_truth.Obstacles relative position sectors and distance bands",
        ]
        decision_rule = (
            "Reject possible same-sector relative occupancy conflicts; choose the "
            "lowest-effort remaining symbolic route. No physical clearance is inferred."
        )
        candidate_decisions = _assessment_records(assessments, scene)
        requirements: list[dict[str, Any]] = []
    elif method == "proxemics":
        choice = result["baseline"].proxemics_choice
        assessments = result["baseline"].path_assessments["proxemics"]
        inputs = [
            "SNEI ground_truth.Agents relative position sectors and distance bands",
            "SNEI ground_truth.Obstacles relative position sectors and distance bands",
        ]
        decision_rule = (
            "Reject possible same-sector occupancy and candidates within one adjacent "
            "bearing sector of an annotated agent; choose lowest-effort remaining route."
        )
        candidate_decisions = _assessment_records(assessments, scene)
        requirements = []
    elif method == "direct_vlm":
        choice = result["prediction"]["direct_path_choice"]
        inputs = ["image pixels", "fixed direct-route VLM prompt"]
        decision_rule = "Use the VLM's parsed route response; no annotation geometry is used."
        selected_path = next(
            (path for path in default_paths(relative=relative) if path.name == choice), None
        )
        audit = (
            assess_path(scene, selected_path, (), "geometry")
            if selected_path is not None
            else None
        )
        candidate_decisions = {
            "raw_response": result["prediction"]["direct_path_response"],
            "posthoc_annotation_geometry_audit": (
                {
                    "used_for_selection": False,
                    "physical_collision_measured": not relative,
                    "possible_relative_occupancy_conflict": audit.relative_conflict,
                    "violation_ids": list(audit.violation_ids),
                    "spatial_evidence": path_scene_clearances(
                        scene, selected_path
                    ),
                }
                if audit is not None
                else {"used_for_selection": False, "reason": "model selected wait"}
            ),
        }
        requirements = []
    elif method == "explicit_requirement_vlm":
        choice = result["proposed_choice"]
        inputs = [
            "image pixels for VLM scene-interaction prediction",
            "SNEI ground_truth.Agents relative sectors, proximity bands, and group counts",
            "SNEI ground_truth.Obstacles relative position sectors and distance bands",
            "balanced/custom navigation profile",
        ]
        decision_rule = (
            "Gate personalized relative-sector interaction requirements with the VLM "
            "group prediction; reject possible same-sector occupancy and any candidate "
            "overlapping a hard social requirement; choose lowest-effort accepted route."
        )
        candidate_decisions = _assessment_records(
            result["assessments"], scene, result["requirements"]
        )
        requirements = _requirement_records(result["requirements"])
    elif method == "risk_aware_vlm":
        choice = result["risk_aware_choice"]
        inputs = [
            "image pixels for VLM interaction and route suggestions",
            "SNEI ground_truth.Agents relative sectors, proximity bands, and group counts",
            "SNEI ground_truth.Obstacles relative sectors and distance bands",
            "balanced/custom navigation profile",
        ]
        decision_rule = (
            "Hard reject occupancy and applicable hard social constraints, then minimize symbolic "
            "route effort plus profile-weighted relative-cell intrusion costs and VLM/"
            "user preferences; wait when the best score reaches the profile threshold."
        )
        candidate_decisions = list(result["risk_aware_path_scores"])
        requirements = _requirement_records(result["requirements"])
    else:
        raise ValueError(f"Unknown prediction method: {method}")

    route_intention, action_basic, cardinal, degree = _route_fields(choice)
    prediction: dict[str, Any] = {
        "Robot": {
            "Action Intention": route_intention,
            "Action": {
                "Basic": action_basic,
                "Cardinal": cardinal,
                "Degree": degree,
            },
        },
        "route_choice": choice,
        "method": method,
        "predicted_fields": [
            "Robot.Action Intention",
            "Robot.Action.Basic",
            "Robot.Action.Cardinal",
            "Robot.Action.Degree",
        ],
    }
    if method in {"direct_vlm", "explicit_requirement_vlm", "risk_aware_vlm"}:
        prediction["vision_model"] = {
            "context": result["prediction"].get("context"),
            "scene_interaction": result["prediction"]["scene_interaction"],
            "active_group": result["prediction"]["active_group"],
            "active_group_response": result["prediction"][
                "active_group_response"
            ],
            "direct_path_response": result["prediction"]["direct_path_response"],
        }

    grounding: dict[str, Any] = {
        "input_sources": inputs,
        "decision_rule": decision_rule,
        "social_requirement_library": result["social_requirement_library"],
        "candidate_path_generator": {
            "representation": (
                "frontal symbolic lane at all distance bands, without inferred turning geometry"
                if relative
                else "synthetic Cartesian curve for controlled simulator examples"
            ),
            "route_lanes": {
                "straight": "center",
                "bypass_left": "left",
                "bypass_right": "right",
            },
            "route_effort": {"straight": 1.0, "bypass_left": 1.25, "bypass_right": 1.25}
            if relative
            else None,
            "wait": "no movement candidate",
        },
        "requirements": requirements,
        "candidate_decisions": candidate_decisions,
    }
    if relative:
        grounding["relative_spatial_inputs"] = describe_relative_grounding(
            scene,
            result["prediction"]["active_group"]
            if method in {"explicit_requirement_vlm", "risk_aware_vlm"}
            else None,
        )
    if method in {"explicit_requirement_vlm", "risk_aware_vlm"}:
        grounding["interaction_grounding"] = {
            "vlm_prediction": result["prediction"]["active_group"],
            "participant_selection": (
                "Explicit structured participant IDs only. Uncertain associations are excluded. "
                "No inter-person metric distances are inferred."
            ),
            "candidate_selection_trace": describe_relative_grounding(
                scene, result["prediction"]["active_group"]
            ),
            "profile": profile.to_dict(),
        }
    if method in {"geometry", "proxemics", "explicit_requirement_vlm"}:
        grounding["selected_route_reason"] = (
            "Shortest candidate accepted by this method's stated checks."
            if choice != "wait"
            else "No candidate passed this method's hard checks; selected wait."
        )
    elif method == "risk_aware_vlm":
        context_key = "|".join(
            (
                " ".join(scene.interaction_type.lower().split()),
                " ".join(scene.crowd_density.lower().split()),
            )
        )
        preferred_route = profile.preferred_routes.get(context_key)
        if preferred_route == "wait" and choice == "wait":
            grounding["selected_route_reason"] = (
                "User feedback profile prefers waiting in this interaction/crowd context."
            )
        elif choice != "wait":
            grounding["selected_route_reason"] = (
                "Lowest-score candidate without a possible relative occupancy conflict, "
                "under the saved profile."
            )
        else:
            grounding["selected_route_reason"] = (
                "No candidate passed the relative hard-conflict check or the best score met the wait threshold."
            )

    return {
        "dataset": {
            "id": DATASET_ID,
            "config": result["dataset_config"],
            "split": "train",
            "row_index": scene.metadata["row_index"],
            "image_sha256": result["image_sha256"],
        },
        "sample_id": scene.sample_id,
        "ground_truth": result["source_ground_truth"],
        "prediction": prediction,
        "grounding": grounding,
        "evaluation": {
            "raw_snei_action_intention": scene.robot_intention,
            "raw_snei_action_basic": _raw_action_basic(
                result["source_ground_truth"]
            ),
            "coarse_reference_class": result["target_intention"],
            "coarse_action_basic_reference_class": result["target_action_basic"],
            "included_in_metrics": result["evaluation_included"],
            "exclusion_reason": result["evaluation_exclusion_reason"],
            "duplicate_of_row_index": result["duplicate_of_row_index"],
        },
    }


def _raw_action_basic(ground_truth: dict[str, Any]) -> str | None:
    robot = ground_truth.get("Robot")
    if not isinstance(robot, dict):
        return None
    action = robot.get("Action")
    if not isinstance(action, dict):
        return None
    action_basic = action.get("Basic")
    return action_basic if isinstance(action_basic, str) else None


def _route_fields(choice: str) -> tuple[str, str, str, str]:
    return {
        "straight": ("Move Straight", "Move Forward", "North", "0 Degrees"),
        "bypass_left": ("Bypass", "Turn Left", "North West", "315 Degrees"),
        "bypass_right": ("Bypass", "Turn Right", "North East", "45 Degrees"),
        "wait": ("Wait For Clear Path", "Stop", "Stop", "N/A"),
    }[choice]


def _assessment_records(
    assessments: tuple[Any, ...],
    scene: Scene,
    requirements: tuple[Any, ...] = (),
) -> list[dict[str, Any]]:
    return [
        {
            "path": item.path.name,
            "route_effort": item.path.length,
            "accepted": item.accepted,
            "physical_collision_measured": not (
                scene.metadata.get("spatial_representation") == "qualitative_relative"
            ),
            "possible_relative_occupancy_conflict": item.relative_conflict,
            "violation_ids": list(item.violation_ids),
            "spatial_evidence": path_scene_clearances(scene, item.path),
            "requirement_measurements": [
                measure_requirement_path(item.path, requirement)
                for requirement in requirements
            ],
        }
        for item in assessments
    ]


def _requirement_records(requirements: tuple[Any, ...]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in requirements:
        record: dict[str, Any] = {
            "requirement_id": item.requirement_id,
            "kind": item.kind,
            "participant_ids": list(item.participant_ids),
        }
        if item.relative_cells:
            record["relative_cells"] = [list(cell) for cell in item.relative_cells]
            record["grounding_evidence"] = list(item.grounding_evidence)
            record["measurement_units"] = "qualitative bearing-sector and distance-band cells"
        else:
            record["radius"] = item.radius
        for name in ("center", "segment_start", "segment_end", "direction"):
            point = getattr(item, name)
            if point is not None:
                record[name] = {"x": point.x, "y": point.y}
        if item.kind == "viewing_region":
            record["max_range_m"] = item.max_range
            record["half_angle_degrees"] = item.half_angle_degrees
        records.append(record)
    return records


def _write_report(
    path: Path,
    metrics: dict[str, Any],
    controlled: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    lines = [
        "# Local VLM social-navigation experiment",
        "",
        f"- Dataset: `{manifest['dataset_id']}` / `{manifest['dataset_config']}`",
        f"- Dataset revision: `{manifest['dataset_revision']}`",
        f"- VLM: `{manifest['model_id']}`",
        f"- Model revision: `{manifest['model_revision']}`",
        f"- Model source: `{manifest.get('model_source', manifest['model_id'])}`",
        f"- Local model directory: `{manifest.get('model_path') or 'not used'}`",
        f"- Cached model snapshot: `{manifest.get('model_snapshot_path') or 'not resolved'}`",
        f"- License: `{manifest['model_license']}`",
        f"- Inference: {manifest['inference_mode']}",
        f"- Device/dtype: `{manifest['device']}` / `{manifest['dtype']}`",
        f"- Parquet rows processed: {manifest['processed_rows']}",
        f"- Unique non-conflicting images scored: {manifest['evaluation_rows']}",
        f"- Navigation profile: `{manifest['navigation_profile']['profile_name']}`",
        f"- Requirement library: `{manifest['social_requirement_library']['library_id']}` "
        f"`{manifest['social_requirement_library']['library_version']}`",
        f"- Evaluation timestamp: `{manifest['evaluation_timestamp_utc']}`",
        "- Dataset split: `train` (the Hub card does not provide a held-out test split)",
        "",
        "Exact duplicate images with identical annotations are retained in the "
        "per-row prediction files but counted once. Images with conflicting "
        "annotations are retained but excluded from metrics.",
        "",
        "## Image-based interaction recognition",
        "",
        "The pretrained VLM receives each image and predicts whether an active "
        "social group is visible. This prediction is compared with the binary "
        "active-interaction label derived from SNEI agent annotations.",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key in ("annotated_scenes", "accuracy", "precision", "recall", "f1"):
        value = metrics["interaction_recognition"][key]
        lines.append(
            f"| {key} | {'n/a' if value is None else f'{value:.3f}' if isinstance(value, float) else value} |"
        )
    lines.extend(
        [
            "",
            "## Method comparison",
            "",
            "| Method | Accuracy | Macro-F1 | Examples |",
            "|---|---:|---:|---:|",
        ]
    )
    for method, values in metrics["method_action_intention_metrics"].items():
        accuracy = values["accuracy"]
        lines.append(
            f"| {method} | {'n/a' if accuracy is None else f'{accuracy:.3f}'} "
            f"| {values['macro_f1']:.3f} | {values['mapped_examples']} |"
        )
    geometry_f1 = metrics["method_action_intention_metrics"]["geometry"]["macro_f1"]
    proposed_f1 = metrics["method_action_intention_metrics"]["risk_aware_vlm"]["macro_f1"]
    lines.extend(
        [
            "",
            f"The proposed risk-aware method's macro-F1 ({proposed_f1:.3f}) is "
            f"{'above' if proposed_f1 > geometry_f1 else 'below' if proposed_f1 < geometry_f1 else 'equal to'} "
            f"the geometry baseline ({geometry_f1:.3f}) on this coarse action-label proxy. "
            "This comparison is descriptive and is not evidence of route quality or safety.",
        ]
    )
    lines.extend(
        [
            "",
            "### Cross-check against `Robot.Action.Basic`",
            "",
            "For this separate coarse check, `Move Forward` maps to straight, "
            "`Stop` to wait, and either turn command to bypass. This does not "
            "capture turn direction or judge candidate trajectories.",
            "",
            "| Method | Accuracy | Macro-F1 | Examples |",
            "|---|---:|---:|---:|",
        ]
    )
    for method, values in metrics["method_action_basic_metrics"].items():
        accuracy = values["accuracy"]
        lines.append(
            f"| {method} | {'n/a' if accuracy is None else f'{accuracy:.3f}'} "
            f"| {values['macro_f1']:.3f} | {values['mapped_examples']} |"
        )
    lines.extend(
        [
            "",
            metrics["scoring_note"],
            "",
            "Geometry-only and proxemics are deterministic baselines. Direct VLM "
            "chooses a route from the image. The strict explicit-requirement VLM "
            "condition rejects candidates overlapping its grounded relative-cell "
            "constraints. The risk-aware condition hard-rejects possible same-sector "
            "occupancy and hard social conflicts, then scores remaining routes by symbolic effort, "
            "relative-cell intrusion cost, and direct/user route preferences. It waits "
            "when the best score reaches the profile threshold. Neither method measures "
            "physical collision clearance.",
            "",
            "## Selected-route diagnostics",
            "",
            "| Method | Moving routes | Possible relative-occupancy conflicts | Physical clearance measured | Social-rule violations |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method, values in metrics["moving_route_violation_rates"].items():
        social = values.get("predicted_social_violations", "n/a")
        lines.append(
            f"| {method} | {values['moving_routes']} "
            f"| {values['possible_relative_occupancy_conflicts']} "
            f"| {'yes' if values['physical_clearance_measured'] else 'no'} | {social} |"
        )
    lines.extend(
        [
            "",
            "The verifier uses SNEI's categorical egocentric sectors, distance "
            "bands, obstacles, and group counts as oracle spatial inputs. It does "
            "not invent Cartesian locations, meter clearances, or inter-person "
            "distances. Candidate VLM-mode interaction participants are limited to "
            "explicit structured participant associations. SNEI engagement labels are recorded but "
            "not used for that selection. The VLM receives image pixels only.",
            "",
            "The geometry-only method uses only SNEI's annotated spatial fields "
            "and its saved prediction has no VLM output. Its fixed route-selection "
            "description and candidate occupancy checks are deterministic rule "
            "evidence, not generated scene-understanding or free-form reasoning. "
            "Per-method `ground_truth` preserves the original SNEI annotation, "
            "including any source `Description` fields.",
            "",
            "Relative-occupancy and requirement diagnostics are outputs of the same "
            "heuristic rule system and are not independent safety measurements. "
            "Physical collision risk cannot be established from SNEI's relative "
            "labels alone. Requirement and decision traces record source fields, "
            "parser precedence, uncertainty, selected participants, and generated cells.",
            "",
            "## Requirement library and personalization",
            "",
            f"The reusable rule library is `{manifest['social_requirement_library']['config_file']}` "
            f"(SHA-256 `{manifest['social_requirement_library']['sha256']}`). Its rule IDs "
            "and versions, grounding sources, participant selectors, uncertainty, and "
            "generated relative cells are included in each method's prediction trace.",
            "",
            "The saved profile parameters are:",
            "",
            "| Setting | Value |",
            "|---|---:|",
        ]
    )
    for key, value in manifest["navigation_profile"].items():
        if key == "preferred_routes":
            rendered = json.dumps(value, sort_keys=True) or "{}"
        else:
            rendered = str(value)
        lines.append(f"| `{key}` | `{rendered}` |")
    lines.extend(
        [
            "",
            "To record a contextual route preference and apply it in a later run, "
            "copy the balanced profile, then run:",
            "",
            "```bash",
            "cp configs/balanced.json configs/my_profile.json",
            "ads-social-nav feedback --prediction-file "
            f"results/qwen2_vl_7b_snei_{manifest['dataset_config']}/predictions/risk_aware_vlm.jsonl "
            "--row-index 12 --preferred-route bypass_left "
            "--profile configs/my_profile.json --feedback-log data/my_feedback.jsonl",
            f"ads-social-nav run --config {manifest['dataset_config']} "
            "--profile configs/my_profile.json",
            "```",
            "",
            "Feedback updates the profile's latest preference for the normalized "
            "`Interaction_Type|Crowd Density` context and appends the event to JSONL. "
            "It does not train the VLM, rewrite prior predictions, or relax hard "
            "relative-occupancy checks.",
            "",
            "The saved profile used for this evaluation has an empty `preferred_routes` "
            "map, so this run did not use recorded feedback. Feedback is for user "
            "preference adaptation; it is not model training and does not guarantee "
            "higher agreement with the SNEI action-label proxy.",
            "",
            "A bounded deterministic natural-language preference command can replan "
            "one saved VLM scene. It records the instruction and interpretation, "
            "profile before/after, sample/context, VLM route suggestion, relative "
            "grounding, requirement provenance, candidate score breakdowns, selected "
            "route, and concise evidence-based rationale in an append-only JSONL trace. "
            "Rejected instructions are recorded with the reason and unchanged profile. "
            "The default local trace is `data/personalization_traces.jsonl`; it is "
            "git-ignored and contains user-entered text, so review before sharing. "
            "The trace does not record hidden chain-of-thought.",
            "",
            "```bash",
            "ads-social-nav personalize --prediction-file "
            f"results/qwen2_vl_7b_snei_{manifest['dataset_config']}/predictions/risk_aware_vlm.jsonl "
            '--row-index 12 --instruction "I prefer the right route and give people more space." '
            "--profile configs/my_profile.json --trace-file data/my_personalization.jsonl",
            "```",
            "",
            "## Controlled geometry tests",
            "",
            controlled["label_source"] + ".",
            "",
            f"- Geometry accuracy: {controlled['geometry_vs_expected']['accuracy']:.3f}",
            f"- Explicit-rule accuracy: {controlled['proposed_vs_expected']['accuracy']:.3f}",
            "",
            "This six-path test checks implementation behavior only; it is not an "
            "independent benchmark or human evaluation.",
            "",
            "## Cost and privacy",
            "",
            "The model is downloaded as public Apache-2.0 weights and runs locally "
            "with Transformers/PyTorch. This code does not call a paid or hosted "
            "inference API and does not upload SNEI images. The first run downloads "
            "the model checkpoint; later runs reuse the local Hugging Face cache. "
            f"The resolved snapshot path used by this run is "
            f"`{manifest.get('model_snapshot_path') or 'not resolved'}`. The "
            "standalone project copy is at `models/Qwen2-VL-7B-Instruct/`; "
            "future runs use it by default when present.",
            "",
            "## Limitations",
            "",
            "- Uses a pretrained model without fine-tuning; all inference is local.",
            "- SNEI action intention is only a coarse proxy for preferred paths.",
            "- This SNEI config contains a `train` split only and has repeated "
            "images; results are descriptive, not held-out test performance.",
            "- Relative sectors/range bands come from SNEI annotations, not "
            "image-based localization; physical geometry and collision clearance "
            "are not evaluated.",
            "- Symbolic route lanes and route-effort scores are prototype abstractions, "
            "not executable trajectories or a deployed navigation planner.",
            "- User profiles customize comfort/risk trade-offs; the provided "
            "profiles are not calibrated for any individual and do not guarantee "
            "higher intention accuracy.",
            "- Risk-cost and wait thresholds are heuristics, not calibrated against "
            "human judgments or optimized on a held-out split.",
            "",
            "## Reproducibility",
            "",
            f"- Dataset SHA-256: `{manifest['dataset_sha256']}`",
            f"- Resume cache: `{Path(manifest['cache_file']).name}`",
            "- Full rerun: `ads-social-nav run --config "
            + f"{manifest['dataset_config']}`",
            "- For offline inference after downloading weights, add `--offline`.",
            "",
        ]
    )
    lines.insert(0, "Compatibility runner output. Use the portable study for controlled v2 experiments. Historical action agreement is a proxy metric.\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def _counts(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _write_json(path: Path, contents: Any) -> None:
    path.write_text(json.dumps(contents, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _requirement_library_manifest(path: Path) -> dict[str, str]:
    library = load_requirement_library(path)
    return {
        "library_id": library["library_id"],
        "library_version": library["library_version"],
        "config_file": str(path.resolve()),
        "sha256": _sha256_file(path),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
