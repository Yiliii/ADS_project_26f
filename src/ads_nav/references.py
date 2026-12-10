"""Dataset and manually declared references, kept separate from inference inputs.

This entry point shares metric definitions with the study evaluator.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from ads_nav.dataset import iter_snei_records, parse_scene, engagement_state
from ads_nav.study import (read_jsonl, write_jsonl, write_json, file_digest, digest,
                           evaluate)

TYPES = {"conversation", "photography", "group_activity", "independent_people", "unknown"}


def text(value):
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value.strip() if isinstance(value, str) else ""


def dataset_reference(annotation, scene, identifier, row_index, type_map):
    """Conservative conversion. Never infer pair membership from engagement alone."""
    states = [engagement_state(a.engagement) for a in scene.agents]
    exists = True if True in states else (False if states and all(s is False for s in states) else None)
    description = annotation.get("Description", {})
    description = description if isinstance(description, dict) else {}
    robot = annotation.get("Robot", {})
    robot = robot if isinstance(robot, dict) else {}
    action = robot.get("Action", {})
    action = action if isinstance(action, dict) else {}
    basic = text(action.get("Basic")).lower()
    action_class = {"move forward": "straight", "stop": "wait", "turn left": "bypass", "turn right": "bypass"}.get(basic)
    raw_type = text(annotation.get("Interaction_Type"))
    mapped_type = type_map.get(raw_type, raw_type if raw_type in TYPES else None)
    if mapped_type is not None and mapped_type not in TYPES:
        raise ValueError(f"Invalid interaction type mapping for {raw_type!r}")
    caption = text(description.get("Perception"))
    explanation = text(description.get("Chain of Thought Reasoning"))
    return {"sample_id": identifier, "annotator_id": "SNEI", "provenance": "dataset",
        "interaction_exists": exists, "people_count": None, "interaction_type": mapped_type,
        "groups": None, "requirements": None, "acceptable_routes": {}, "qa": [],
        "caption_references": [caption] if caption else [],
        "explanation_references": [explanation] if explanation else [],
        "explanation_reviews": {}, "action_class": action_class,
        "source": {"dataset": "SNEI", "row_index": row_index, "mapping_version": "snei-reference/1",
                   "original_interaction_type": raw_type, "original_action_basic": action.get("Basic"),
                   "annotated_roster_people_count": sum(a.people_count for a in scene.agents),
                   "engagement_labels": {a.agent_id: a.engagement for a in scene.agents}},
        "limitations": ["Engagement existence is an annotation derived proxy, not group membership.",
            "Roster counts assist inference and are not independent counting targets.",
            "Turn commands mapped to bypass are action agreement proxies, not route acceptability.",
            "Dataset reasoning text may address a different action from the planner explanation."]}


def export_references(parquet, output, scenes=None, type_map_path=None):
    type_map = json.loads(type_map_path.read_text()) if type_map_path else {}
    if not isinstance(type_map, dict) or any(not isinstance(k, str) or v not in TYPES for k,v in type_map.items()):
        raise ValueError("Type map must map exact source strings to supported interaction types")
    raw, hashes = [], defaultdict(set)
    for index, annotation, image in iter_snei_records(parquet):
        if image is None:
            continue
        try:
            scene = parse_scene(annotation, index)
        except ValueError:
            continue
        original = json.loads(annotation)
        identifier = hashlib.sha256(image).hexdigest()
        hashes[identifier].add(digest(original))
        raw.append((identifier, index, original, scene))
    selected = {r["sample_id"] for r in read_jsonl(scenes)} if scenes else None
    rows, originals, included = [], [], set()
    for identifier, index, original, scene in raw:
        if len(hashes[identifier]) != 1 or identifier in included or (selected is not None and identifier not in selected):
            continue
        included.add(identifier)
        rows.append(dataset_reference(original, scene, identifier, index, type_map))
        originals.append({"sample_id": identifier, "row_index": index, "annotation_json": json.dumps(original, ensure_ascii=False)})
    if selected is not None and selected != included:
        raise ValueError(f"{len(selected - included)} requested scenes have no unambiguous dataset reference")
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "references.dataset.jsonl", rows)
    write_jsonl(output / "references.original.jsonl", originals)
    write_json(output / "references.manifest.json", {"schema": "ads-references/1", "rows": len(rows),
        "parquet_sha256": file_digest(parquet), "scenes_sha256": file_digest(scenes) if scenes else None,
        "type_map": type_map, "reference_fields_available": dict(Counter(
            key for r in rows for key in ("interaction_exists", "interaction_type", "action_class") if r[key] is not None)),
        "unmapped_interaction_types": dict(Counter(r["source"]["original_interaction_type"] for r in rows if r["interaction_type"] is None))})


def evaluate_reference_set(decisions_path: Path, labels_path: Path, output: Path, language: bool = False,
                           bert_model: str | None = None, reviews_path: Path | None = None) -> None:
    evaluate(decisions_path, labels_path, output, language, bert_model, reviews_path,
             allowed_provenance=frozenset({"human", "manual", "dataset", "authored"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export-snei")
    export.add_argument("--parquet", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--scenes", type=Path)
    export.add_argument("--type-map", type=Path)
    ev = commands.add_parser("evaluate")
    ev.add_argument("--decisions", type=Path, required=True)
    ev.add_argument("--dataset-labels", type=Path)
    ev.add_argument("--manual-labels", type=Path)
    ev.add_argument("--output", type=Path, required=True)
    ev.add_argument("--language", action="store_true")
    ev.add_argument("--bert-model")
    ev.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    if args.command == "export-snei":
        export_references(args.parquet, args.output, args.scenes, args.type_map)
        return
    if not args.dataset_labels and not args.manual_labels:
        parser.error("Supply --dataset-labels, --manual-labels, or both")
    # Validate both sources before writing reports. Never silently override or pool them.
    sources = []
    for name, path, permitted in (("dataset", args.dataset_labels, {"dataset"}),
                                  ("manual", args.manual_labels, {"human", "manual", "authored"})):
        if path:
            labels = read_jsonl(path)
            if not labels or any(r.get("provenance") not in permitted for r in labels):
                raise ValueError(f"{name} reference file is empty or has incorrect provenance")
            sources.append((name, path))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, path in sources:
        evaluate_reference_set(args.decisions, path, args.output / f"metrics.{name}.json",
                               args.language, args.bert_model, args.reviews if name == "manual" else None)
    write_json(args.output / "sources.json", {"reports": [f"metrics.{name}.json" for name, _ in sources],
        "policy": "Separate reports. Manual labels do not overwrite dataset values. Missing labels are excluded.",
        "reference_files": {name: {"path": str(path), "sha256": file_digest(path)} for name, path in sources}})


if __name__ == "__main__":
    main()
