from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

from ads_nav.grounding import infer_requirements
from ads_nav.metrics import classification_metrics
from ads_nav.planning import assess_path, make_path
from ads_nav.types import Agent, Point, Scene


def run_controlled_benchmark() -> dict[str, Any]:
    """Run matched, hand-specified scenes; labels are simulator assertions, not human ratings."""
    first = Agent(
        "Agent1", Point(-0.75, 2.5), "medium", "Single Human",
        "Not Engaging", 1,
    )
    second = Agent(
        "Agent2", Point(0.75, 2.5), "medium", "Single Human",
        "Not Engaging", 1,
    )
    independent = Scene(
        "controlled-independent", "Independent people", "Low", "", "",
        (first, second),
    )
    conversation = replace(
        independent,
        sample_id="controlled-conversation",
        agents=(
            replace(first, engagement="Conversing"),
            replace(second, engagement="Conversing"),
        ),
    )

    photographer = Agent(
        "Agent1", Point(-1.0, 2.0), "medium", "Photographer",
        "Photographing", 1, "photographer",
    )
    subject = Agent(
        "Agent2", Point(0.0, 2.0), "medium", "Subject",
        "Being photographed", 1, "subject",
    )
    photography = Scene(
        "controlled-photography", "Photography", "Low", "One person photographs another.",
        "", (photographer, subject),
    )

    cases = (
        (independent, (make_path("straight", 0.0),), {"straight": True}),
        (
            conversation,
            (
                make_path("straight", 0.0),
                make_path("bypass_left", -2.5),
                make_path("bypass_right", 2.5),
            ),
            {"straight": False, "bypass_left": True, "bypass_right": True},
        ),
        (
            photography,
            (
                make_path("through_view", 1.5),
                make_path("outside_view", -2.5),
            ),
            {"through_view": False, "outside_view": True},
        ),
    )

    evaluation_rows: list[dict[str, object]] = []
    expected: list[bool] = []
    geometry_predictions: list[bool] = []
    proposed_predictions: list[bool] = []
    scenario_choices: dict[str, dict[str, dict[str, str]]] = {}
    for scene, paths, labels in cases:
        requirements = infer_requirements(scene)
        scenario_choices[scene.sample_id] = {}
        for path in paths:
            expected_valid = labels[path.name]
            geometry = assess_path(scene, path, requirements, "geometry").accepted
            proposed = assess_path(scene, path, requirements, "proposed").accepted
            expected.append(expected_valid)
            geometry_predictions.append(geometry)
            proposed_predictions.append(proposed)
            evaluation_rows.append(
                {
                    "scenario": scene.sample_id,
                    "path": path.name,
                    "expected_socially_valid": expected_valid,
                    "geometry_accepts": geometry,
                    "proposed_accepts": proposed,
                    "requirements": [requirement.kind for requirement in requirements],
                }
            )
            scenario_choices[scene.sample_id][path.name] = {
                "geometry": "accept" if geometry else "reject",
                "proposed": "accept" if proposed else "reject",
            }

    return {
        "label_source": "hand-specified simulator assertions; not human annotations",
        "cases": evaluation_rows,
        "geometry_vs_expected": _binary_metrics(expected, geometry_predictions),
        "proposed_vs_expected": _binary_metrics(expected, proposed_predictions),
        "matched_context_choices": scenario_choices,
    }


def _binary_metrics(expected: list[bool], predicted: list[bool]) -> dict[str, float | int]:
    true_positive = sum(actual and guess for actual, guess in zip(expected, predicted))
    true_negative = sum(not actual and not guess for actual, guess in zip(expected, predicted))
    false_positive = sum(not actual and guess for actual, guess in zip(expected, predicted))
    false_negative = sum(actual and not guess for actual, guess in zip(expected, predicted))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    return {
        "accuracy": (true_positive + true_negative) / len(expected) if expected else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "support": len(expected),
    }
