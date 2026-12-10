from __future__ import annotations

from collections import Counter

from ads_nav.planning import intention_class

CLASSES = ("straight", "bypass", "wait")


def classification_metrics(
    predictions: list[str], references: list[str | None]
) -> dict[str, object]:
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have equal length")
    paired = [
        (prediction, reference)
        for prediction, reference in zip(predictions, references)
        if reference in CLASSES
    ]
    confusion = {actual: {predicted: 0 for predicted in CLASSES} for actual in CLASSES}
    for prediction, reference in paired:
        confusion[reference][prediction] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    for label in CLASSES:
        true_positive = confusion[label][label]
        false_positive = sum(confusion[actual][label] for actual in CLASSES if actual != label)
        false_negative = sum(confusion[label][predicted] for predicted in CLASSES if predicted != label)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        support = sum(confusion[label].values())
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        f1_values.append(f1)

    correct = sum(confusion[label][label] for label in CLASSES)
    return {
        "mapped_examples": len(paired),
        "accuracy": correct / len(paired) if paired else None,
        "macro_f1": sum(f1_values) / len(f1_values),
        "per_class": per_class,
        "confusion_matrix": confusion,
        "unmapped_reference_count": len(references) - len(paired),
        "reference_distribution": dict(Counter(reference for reference in references if reference)),
    }


def canonical_reference(label: str) -> str | None:
    return intention_class(label)


def canonical_action_basic(label: str) -> str | None:
    normalized = label.strip().lower()
    if "forward" in normalized:
        return "straight"
    if normalized == "stop" or "stop" in normalized:
        return "wait"
    if "turn" in normalized and any(direction in normalized for direction in ("left", "right")):
        return "bypass"
    return None
