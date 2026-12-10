"""Portable controlled study. References never enter planning or model prompts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics
import time
from typing import Any

from ads_nav.dataset import iter_snei_records, parse_scene, engagement_state
from ads_nav.grounding import (_infer_relative_requirements, infer_requirements,
                               load_requirement_library, DEFAULT_REQUIREMENT_LIBRARY)
from ads_nav.personalization import interpret_preference, _apply_vlm_preference, validate_instruction_scope
from ads_nav.planning import default_paths, score_risk_aware_paths
from ads_nav.profile import NavigationProfile, load_navigation_profile
from ads_nav.types import Agent, CandidatePath, Point, RelativePosition, Scene
from ads_nav.vision import parse_structured_response, parse_personalization_response, ModelOutputError, STRUCTURED_PROMPT_VERSION, STRUCTURED_PROMPT

SCHEMA = "ads-study/2"
ROUTES = {"straight", "bypass_left", "bypass_right", "wait"}
METHODS = ("geometry", "personal", "strict", "strict_personalized", "soft_personalized")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{n}: expected object")
            rows.append(value)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def scene_from_dict(data: dict[str, Any]) -> Scene:
    """Adapter contract for SNEI, authored scenarios or another perception system."""
    data = dict(data)
    agents = []
    for raw in data.pop("agents"):
        a = dict(raw)
        if a.get("position") is not None:
            a["position"] = Point(**a["position"])
        if a.get("relative_position") is not None:
            a["relative_position"] = RelativePosition(**a["relative_position"])
        if type(a.get("people_count")) is not int or a["people_count"] < 1:
            raise ValueError("people_count must be positive")
        agents.append(Agent(**a))
    if len({a.agent_id for a in agents}) != len(agents):
        raise ValueError("Agent IDs must be unique")
    data["agents"] = tuple(agents)
    data["obstacles"] = tuple(Point(**p) for p in data.get("obstacles", []))
    data["relative_obstacles"] = tuple(RelativePosition(**p) for p in data.get("relative_obstacles", []))
    scene = Scene(**data)
    relative = scene.metadata.get("spatial_representation") == "qualitative_relative"
    if relative and (scene.obstacles or any(a.position is not None for a in agents)):
        raise ValueError("Relative scenes cannot mix metric coordinates")
    if not relative and (scene.relative_obstacles or any(a.relative_position is not None for a in agents)):
        raise ValueError("Qualitative observations need the qualitative_relative representation")
    if any(not math.isfinite(v) for p in scene.obstacles for v in (p.x, p.y)):
        raise ValueError("Obstacle coordinates must be finite")
    for a in agents:
        if a.position and not all(math.isfinite(v) for v in (a.position.x, a.position.y)):
            raise ValueError("Coordinates must be finite")
        if a.relative_position and a.relative_position.distance_band not in {"near", "medium", "far", "unknown"}:
            raise ValueError("Invalid distance band")
    return scene


def candidates(row: dict[str, Any], scene: Scene) -> tuple[CandidatePath, ...]:
    if "candidates" not in row:
        return default_paths(relative=scene.metadata.get("spatial_representation") == "qualitative_relative")
    paths = tuple(CandidatePath(r["name"], tuple(Point(**p) for p in r.get("points", [])),
                                r["length"], r.get("relative_lane")) for r in row["candidates"])
    if not paths or len({p.name for p in paths}) != len(paths):
        raise ValueError("Candidates must be nonempty and uniquely named")
    for path in paths:
        if path.name not in ROUTES - {"wait"} or not math.isfinite(path.length) or path.length <= 0:
            raise ValueError("Invalid moving candidate")
        if scene.metadata.get("spatial_representation") == "qualitative_relative":
            if path.relative_lane not in {"center", "left", "right"}:
                raise ValueError("Relative candidate needs a lane")
        elif (len(path.points) < 2 or path.relative_lane is not None
              or any(not math.isfinite(v) for p in path.points for v in (p.x, p.y))):
            raise ValueError("Metric candidate needs at least two finite points and no symbolic lane")
    return paths


def validate_context(row: dict[str, Any], scene: Scene) -> dict[str, Any]:
    context = dict(row.get("context", {}))
    for key in ("raw_response", "prompt_version", "association_source"):
        context.pop(key, None)
    checked = parse_structured_response(json.dumps(context), {a.agent_id for a in scene.agents})
    counts = {a.agent_id: a.people_count for a in scene.agents}
    for group in checked["interactions"]:
        if not group["uncertain"] and sum(counts[i] for i in group["participants"]) < 2:
            raise ValueError("A resolved social group needs at least two people")
    return checked


def export_snei(parquet: Path, output: Path, limit: int | None = None) -> None:
    """Create blind annotation templates and adapter rows. No guessed gold labels."""
    import shutil
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).parent / "assets" / "annotation.html", output / "annotation.html")
    (output / "images").mkdir(exist_ok=True)
    rows, templates, audit = [], [], Counter()
    seen: dict[str, set[str]] = defaultdict(set)
    raw = []
    for index, annotation, image in iter_snei_records(parquet):
        if limit is not None and index >= limit:
            break
        audit["raw_rows"] += 1
        try:
            scene = parse_scene(annotation, index)
        except ValueError:
            audit["invalid_annotation_rows"] += 1
            continue
        if image is None:
            audit["missing_images"] += 1
            continue
        image_hash = hashlib.sha256(image).hexdigest()
        seen[image_hash].add(digest(json.loads(annotation)))
        raw.append((image_hash, scene, image))
    included = set()
    for image_hash, scene, image in raw:
        if len(seen[image_hash]) > 1:
            audit["conflicting_duplicate_rows_excluded"] += 1
            continue
        if image_hash in included:
            audit["identical_duplicate_rows_excluded"] += 1
            continue
        included.add(image_hash)
        identifier = image_hash
        (output / "images" / f"{identifier}.jpg").write_bytes(image)
        scene = replace(scene, sample_id=identifier, robot_intention="", perception="",
                        interaction_type="unknown", metadata={**scene.metadata, "source": "SNEI", "image_sha256": image_hash})
        # No target prose, action or engagement field is sent to the VLM.
        audit["agents"] += len(scene.agents)
        for a in scene.agents:
            audit["ungrounded_agents"] += a.relative_position is None
            audit["unknown_engagement"] += engagement_state(a.engagement) is None
            if a.relative_position:
                audit["bearing_conflicts"] += a.relative_position.bearing_conflict
                audit["unknown_distance"] += a.relative_position.distance_band == "unknown"
        rows.append({"schema": SCHEMA, "sample_id": identifier, "scene": asdict(scene),
                     "image": f"images/{identifier}.jpg", "goal": "forward in the robot egocentric frame",
                     "context": {"active_group": None, "interaction_type": "unknown", "people_count": None,
                                 "interactions": [], "caption": "Context has not been inferred.",
                                 "explanation": "Context has not been inferred."},
                     "context_source": "unresolved", "instruction": None})
        templates.append({"sample_id": identifier, "image": f"images/{identifier}.jpg", "annotator_id": "",
                          "provenance": "human", "interaction_exists": None, "people_count": None,
                          "interaction_type": None, "groups": None, "requirements": None,
                          "acceptable_routes": {r: None for r in sorted(ROUTES)},
                          "qa": [], "caption_references": [], "explanation_references": [],
                          "explanation_reviews": {}, "notes": ""})
    audit["unique_images"] = len(seen)
    audit["included_unique_images"] = len(rows)
    write_jsonl(output / "scenes.jsonl", rows)
    write_jsonl(output / "annotations.blank.jsonl", templates)
    write_json(output / "audit.json", dict(audit))
    write_json(output / "source.json", {"parquet_sha256": file_digest(parquet), "limit": limit, "schema": SCHEMA})


def study_requirements(scene, context, profile, library, library_path):
    """Keep core exclusions fixed while applying optional comfort during ranking."""
    floor = replace(profile, personal_space_buffer_bands=0, interaction_space_buffer_bands=0)
    active = context["active_group"] is not False
    kwargs = {"active_interaction": active, "interactions": context["interactions"], "library_path": library_path}
    core = infer_requirements(scene, profile=floor, **kwargs)
    if scene.metadata.get("spatial_representation") == "qualitative_relative":
        expanded = _infer_relative_requirements(scene, profile, library, active, lateral_comfort=True)
    else:
        expanded = infer_requirements(scene, profile=profile, **kwargs)
    by_id = {requirement.requirement_id: requirement for requirement in expanded}
    comfort = []
    for requirement in core:
        wider = by_id[requirement.requirement_id]
        if wider.relative_cells:
            additional = tuple(sorted(set(wider.relative_cells) - set(requirement.relative_cells)))
            if additional:
                comfort.append(replace(wider, requirement_id="comfort:" + wider.requirement_id,
                                       severity="soft", relative_cells=additional, grounding_evidence=()))
        elif wider.radius > requirement.radius:
            comfort.append(replace(wider, requirement_id="comfort:" + wider.requirement_id, severity="soft"))
    return core + tuple(comfort)


def run_study(source: Path, output: Path, profile: NavigationProfile, library: Path, interpreter: str = "deterministic",
              *, methods: tuple[str, ...] = METHODS) -> None:
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(METHODS):
        raise ValueError("Invalid study methods")
    rows = read_jsonl(source)
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs")
    results = []
    library_config = load_requirement_library(library)
    for row in rows:
        if row.get("schema") != SCHEMA or row["scene"].get("sample_id") != row["sample_id"]:
            raise ValueError("Scene schema or sample identity mismatch")
        scene = scene_from_dict(row["scene"])
        context = validate_context(row, scene)
        if row.get("context_source") == "unresolved":
            raise ValueError("Infer context or supply explicit context before a study run")
        scene = replace(scene, interaction_type=context["interaction_type"], metadata={**scene.metadata, "interactions": context["interactions"]})
        paths = candidates(row, scene)
        personalized = profile
        intent = None
        instruction_error = None
        instruction_status = "not_requested"
        scope_checked = False
        interpretation_elapsed = None
        interpretation_started = time.perf_counter()
        if row.get("instruction"):
            try:
                validate_instruction_scope(row["instruction"])
                scope_checked = True
                if interpreter == "vlm":
                    raw_intent = row.get("personalization")
                    if not isinstance(raw_intent, dict):
                        raise ValueError("Missing VLM personalization. Run infer on instructed scenes first")
                    parsed = parse_personalization_response(json.dumps({k: raw_intent.get(k) for k in ("preferred_route", "space_target", "space_delta", "rationale")}))
                    intent = _apply_vlm_preference(parsed, profile)
                else:
                    intent = interpret_preference(row["instruction"], profile)
                personalized = replace(profile,
                    personal_space_buffer_bands=intent["personal_space_buffer_bands"],
                    interaction_space_buffer_bands=intent["interaction_space_buffer_bands"],
                    preferred_routes={**profile.preferred_routes,
                        f'{" ".join(scene.interaction_type.lower().split())}|{" ".join(scene.crowd_density.lower().split())}': intent["preferred_route"]}
                        if intent.get("preferred_route") else dict(profile.preferred_routes))
                instruction_status = "interpreted"
            except ValueError as error:
                instruction_error = str(error)
                instruction_status = "rejected" if (not scope_checked or interpreter == "deterministic" or row.get("personalization_error_kind") == "unsupported" or "outside the supported range" in str(error)) else "failed"
        interpretation_elapsed = time.perf_counter() - interpretation_started
        # Neutral methods differ only in named components, not perception or paths.
        neutral = replace(profile, preferred_routes={}, vlm_route_preference_weight=0)
        personalized = replace(personalized, vlm_route_preference_weight=0)
        for method in methods:
            selected_profile = personalized if method.endswith("personalized") else neutral
            requirements = study_requirements(scene, context, selected_profile, library_config, library)
            if method == "geometry":
                requirements = ()
            elif method == "personal":
                requirements = tuple(r for r in requirements if r.kind == "personal_space")
            start = time.perf_counter()
            scores = score_risk_aware_paths(scene, paths, requirements, profile=selected_profile,
                                           enforce_hard=method != "soft_personalized")
            eligible = [s for s in scores if s["eligible"]]
            best = min(eligible, key=lambda s: (s["total_cost"], s["route_effort"], s["path"])) if eligible else None
            context_key = f'{" ".join(scene.interaction_type.lower().split())}|{" ".join(scene.crowd_density.lower().split())}'
            forced_wait = selected_profile.preferred_routes.get(context_key) == "wait"
            choice = "wait" if forced_wait or best is None or best["total_cost"] >= selected_profile.wait_cost else best["path"]
            reason = "requested_wait" if forced_wait else ("no_eligible_moving_route" if best is None else
                     ("cost_threshold" if choice == "wait" else "ranked_eligible_candidates"))
            selected_score = next((s for s in scores if s["path"] == choice), None)
            hard_ids = {r.requirement_id for r in requirements if r.severity == "hard"}
            selected_violations = [m["requirement_id"] for m in selected_score["requirement_measurements"]
                                   if m["violated"] and m["requirement_id"] in hard_ids] if selected_score else []
            explanation = f"Selected {choice}. Decision reason: {reason}. Eligible moving candidates: " + (", ".join(s["path"] for s in eligible) or "none") + "."
            results.append({"sample_id": row["sample_id"], "method": method, "choice": choice,
                            "eligible_candidates": [s["path"] for s in eligible], "wait_reason": reason if choice == "wait" else None,
                            "effort_units": ("symbolic" if scene.metadata.get("spatial_representation") == "qualitative_relative" else "meters"),
                            "scores": scores, "requirements": [asdict(r) for r in requirements],
                            "selected_violation_ids": selected_violations, "trace_explanation": explanation,
                            "grounding_limits": (["Photography viewing geometry unavailable for these observations or roles"] if context["interaction_type"] == "photography" and not any(r.kind == "viewing_region" for r in requirements) and method not in {"geometry", "personal"} else []),
                            "context": context, "context_source": row["context_source"],
                            "qa_answers": row.get("qa_answers", {}),
                            "spatial_coverage": {"agents": len(scene.agents), "ungrounded_agents": sum(a.position is None and a.relative_position is None for a in scene.agents), "unknown_distance_agents": sum(a.relative_position is not None and a.relative_position.distance_band == "unknown" for a in scene.agents), "bearing_conflicts": sum(a.relative_position is not None and a.relative_position.bearing_conflict for a in scene.agents)},
                            "instruction": row.get("instruction"), "instruction_id": row.get("instruction_id"),
                            "source_sample_id": row.get("source_sample_id", row["sample_id"]), "interpretation": intent,
                            "instruction_error": instruction_error, "instruction_status": instruction_status, "profile": selected_profile.to_dict(),
                            "instruction_applied": method.endswith("personalized") and intent is not None,
                            "interpretation_latency_s": row.get("personalization_latency_s") if interpreter == "vlm" else interpretation_elapsed,
                            "planner_latency_s": time.perf_counter() - start})
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "decisions.jsonl", results)
    code_root = Path(__file__).parent
    write_json(output / "manifest.json", {"schema": SCHEMA, "source_sha256": file_digest(source),
        "library_sha256": file_digest(library), "library": json.loads(library.read_text()),
        "profile": profile.to_dict(), "interpreter": interpreter, "methods": methods, "python": platform.python_version(),
        "source_files": {p.name: file_digest(p) for p in sorted(code_root.glob("*.py"))},
        "route_abstraction": "frontal-lanes/2", "comfort_policy": "fixed-core-soft-envelope/1", "waiting_scope": "defer decision, not a verified stationary trajectory",
        "sample_count": len(rows), "decision_count": len(results)})


def infer_context(source: Path, output: Path, model_path: Path, backend: str | None = None, reuse_context: bool = False) -> None:
    from ads_nav.vision import LocalSocialNavigationVLM
    import importlib
    factory = LocalSocialNavigationVLM
    if backend:
        module, name = backend.split(":", 1)
        factory = getattr(importlib.import_module(module), name)
    model = factory(model_path=model_path.expanduser(), offline=True)
    rows = read_jsonl(source)
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate inference sample IDs")
    import inspect
    backend_source = inspect.getsourcefile(factory)
    model_root = Path(getattr(model, "model_source", model_path.expanduser()))
    config_hashes = {p.name: file_digest(p) for p in model_root.glob("*.json")}
    weight_stats = {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                    for pattern in ("*.safetensors", "*.bin") for p in model_root.glob(pattern)}
    identity = {"input_sha256": file_digest(source), "model_path": str(model_root.resolve()),
        "model_id": getattr(model, "model_id", backend), "model_revision": getattr(model, "revision", None),
        "backend": backend or "ads_nav.vision:LocalSocialNavigationVLM", "reuse_context": reuse_context, "prompt": STRUCTURED_PROMPT,
        "prompt_version": STRUCTURED_PROMPT_VERSION, "generation": {"do_sample": False, "max_new_tokens": 512},
        "local_model_configs": config_hashes, "weight_file_stats": weight_stats,
        "inference_source_sha256": file_digest(Path(__file__).parent / "vision.py"),
        "workflow_source_sha256": file_digest(Path(__file__)),
        "backend_source_sha256": file_digest(Path(backend_source)) if backend_source else None,
        "association_note": "Qualitative annotation assisted. Participant correctness requires independent labels."}
    cache_path = output.with_suffix(".cache.jsonl")
    identity_key = digest(identity)
    cache = {}
    if cache_path.exists():
        existing = read_jsonl(cache_path)
        if not existing or existing[0].get("identity") != identity_key:
            raise ValueError("Inference cache configuration changed. Choose a new output path")
        for record in existing[1:]:
            key = record["sample_id"]
            if key in cache:
                raise ValueError("Duplicate inference cache entry")
            cache[key] = record
    else:
        write_jsonl(cache_path, [{"identity": identity_key}])
    errors = []
    for index, row in enumerate(rows):
        scene = scene_from_dict(row["scene"])
        roster = [{"agent_id": a.agent_id, "people_count": a.people_count,
                   "position": ({k: asdict(a.relative_position)[k] for k in
                       ("bearing_sector", "distance_band", "bearing_conflict")} if a.relative_position else None)}
                  for a in scene.agents]
        image_path = (source.parent / row["image"]).resolve()
        image = image_path.read_bytes()
        image_sha = hashlib.sha256(image).hexdigest()
        cached = cache.get(row["sample_id"])
        if cached and cached["image_sha256"] != image_sha:
            raise ValueError("Image changed since inference cache was created")
        try:
            if not cached:
                if reuse_context:
                    if row.get("context_source") == "unresolved":
                        raise ValueError("Cannot reuse unresolved context")
                    validate_context(row, scene)
                    context = row["context"]
                else:
                    context = model.predict_context(image, roster)
                # Validate backend adapters against exactly the same contract.
                checked = {k: context[k] for k in ("active_group", "interaction_type", "people_count", "interactions", "caption", "explanation")}
                parse_structured_response(json.dumps(checked), {a.agent_id for a in scene.agents})
                cached = {"sample_id": row["sample_id"], "image_sha256": image_sha, "context": context}
                if row.get("instruction"):
                    instruction_scope_ok = False
                    try:
                        validate_instruction_scope(row["instruction"])
                        instruction_scope_ok = True
                        started = time.perf_counter()
                        cached["personalization"] = model.interpret_personalization(image, row["instruction"],
                            {"interaction_type": context["interaction_type"], "crowd_density": scene.crowd_density},
                            NavigationProfile().to_dict())
                        cached["personalization_latency_s"] = time.perf_counter() - started
                    except ValueError as error:
                        cached["personalization_error"] = str(error)
                        cached["personalization_error_kind"] = "unsupported" if not instruction_scope_ok or "did not identify a supported" in str(error) else "invalid_model_output"
                if row.get("questions"):
                    cached["qa_answers"] = model.answer_questions(image, row["questions"], roster)
                with cache_path.open("a") as stream:
                    stream.write(json.dumps(cached) + "\n")
            row["context"] = cached["context"]
            row["context_source"] = row["context_source"] if reuse_context else "vlm_annotation_assisted"
            for key in ("personalization", "personalization_error", "personalization_error_kind", "personalization_latency_s", "qa_answers"):
                if key in cached:
                    row[key] = cached[key]
        except (ModelOutputError, KeyError, ValueError) as error:
            row["context_source"] = "unresolved"
            errors.append({"sample_id": row["sample_id"], "error": str(error),
                           "raw_response": getattr(error, "raw_response", None)})
        row["image"] = str(image_path)
        print(f"Context inference {index + 1}/{len(rows)}", flush=True)
    write_jsonl(output, rows)
    write_json(output.with_suffix(".manifest.json"), {**identity, "errors": errors, "valid_contexts": len(rows) - len(errors)})
    if errors:
        raise ValueError(f"{len(errors)} unresolved outputs. Inspect manifest and resume before running the study")


def set_counts(predicted: set, target: set) -> tuple[int, int, int]:
    return len(predicted & target), len(predicted - target), len(target - predicted)


def prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def requirement_key(r: dict[str, Any]) -> tuple:
    return r["kind"], tuple(sorted(r.get("participant_ids", r.get("participants", []))))


def evaluate(decisions_path: Path, labels_path: Path, output: Path, language: bool = False,
             bert_model: str | None = None, reviews_path: Path | None = None, *,
             allowed_provenance: frozenset[str] = frozenset({"human"})) -> None:
    decisions = read_jsonl(decisions_path)
    labels = read_jsonl(labels_path)
    reviews = read_jsonl(reviews_path) if reviews_path else []
    if len({(r["sample_id"], r["annotator_id"]) for r in reviews}) != len(reviews):
        raise ValueError("Duplicate explanation reviewer and sample")
    for review in reviews:
        if review.get("provenance") != "human" or not review.get("annotator_id"):
            raise ValueError("Explanation reviews require human provenance and annotator ID")
    ids = {r["sample_id"] for r in decisions}
    if len({(r["sample_id"], r["method"]) for r in decisions}) != len(decisions):
        raise ValueError("Duplicate decision keys")
    keys = [(r["sample_id"], r.get("annotator_id")) for r in labels]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate sample and annotator keys")
    if any(r["sample_id"] not in ids for r in reviews):
        raise ValueError("Explanation reviews contain unknown samples")
    if any(r["sample_id"] not in ids for r in labels):
        raise ValueError("Labels contain samples absent from decisions")
    for row in labels:
        if row.get("provenance") not in allowed_provenance or not row.get("annotator_id"):
            raise ValueError("References require a declared source and reference author ID")
        if row.get("action_class") not in {None, "straight", "bypass", "wait"}:
            raise ValueError("Invalid action_class")
        if row.get("provenance") == "dataset" and (row.get("groups") is not None or row.get("requirements") is not None or any(v is not None for v in row.get("acceptable_routes", {}).values())):
            raise ValueError("Dataset adapter does not establish groups, requirements or route acceptability")
        if row.get("interaction_exists") is not None and type(row["interaction_exists"]) is not bool:
            raise ValueError("interaction_exists must be boolean or null")
        if row.get("people_count") is not None and (type(row["people_count"]) is not int or row["people_count"] < 0):
            raise ValueError("people_count must be a nonnegative integer or null")
        for route, value in row.get("acceptable_routes", {}).items():
            if route not in ROUTES or (value is not None and type(value) is not bool):
                raise ValueError("Route judgments must be boolean or null")
    by_sample = defaultdict(list)
    for row in labels:
        by_sample[row["sample_id"]].append(row)
    reviews_by_sample = defaultdict(list)
    for row in reviews:
        reviews_by_sample[row["sample_id"]].append(row)
    reports = {}
    language_cache = {}
    for method in sorted({r["method"] for r in decisions}):
        sums = Counter()
        qa = defaultdict(list)
        captions, explanations = [], []
        for decision in (r for r in decisions if r["method"] == method):
            sums["decisions"] += 1
            sums["unresolved_association_scenes"] += bool(decision["context"].get("active_group") and not any(
                g["participants"] and not g["uncertain"] for g in decision["context"]["interactions"]))
            sums["multiple_eligible_scenes"] += len(decision["eligible_candidates"]) > 1
            sums["waits"] += decision["choice"] == "wait"
            sums["moving_selections"] += decision["choice"] != "wait"
            sums["internal_selected_rule_flags"] += bool(decision["selected_violation_ids"])
            if decision["wait_reason"]:
                sums[f'wait_reason_{decision["wait_reason"]}'] += 1
            # Each metric averages judgments within a scene before averaging scenes.
            scene_values = defaultdict(list)
            caption_refs, explanation_refs = [], []
            for label in by_sample[decision["sample_id"]]:
                context = decision["context"]
                for name, key in (("existence_accuracy", "interaction_exists"), ("status_accuracy", "interaction_type"), ("count_accuracy", "people_count")):
                    prediction = context.get({"interaction_exists": "active_group"}.get(key, key))
                    if label.get(key) is not None:
                        scene_values[name].append(float(prediction == label[key]))
                        if key == "interaction_exists":
                            scene_values["existence_tp"].append(int(prediction is True and label[key] is True))
                            scene_values["existence_fp"].append(int(prediction is True and label[key] is False))
                            scene_values["existence_fn"].append(int(prediction is not True and label[key] is True))
                            scene_values["existence_abstention_rate"].append(float(prediction is None))
                        if key == "people_count" and prediction is not None:
                            scene_values["count_mae"].append(abs(prediction - label[key]))
                if label.get("groups") is not None:
                    pred = {(g["type"], tuple(sorted(g["participants"]))) for g in context["interactions"] if not g["uncertain"] and g["participants"]}
                    gold = {(g["type"], tuple(sorted(g["participants"]))) for g in label["groups"]}
                    for name, p, t in (("group", pred, gold),
                                       ("participant", {x for _, members in pred for x in members}, {x for _, members in gold for x in members})):
                        for suffix, count in zip(("tp", "fp", "fn"), set_counts(p, t)):
                            scene_values[f"{name}_{suffix}"].append(count)
                if label.get("requirements") is not None:
                    for suffix, count in zip(("tp", "fp", "fn"), set_counts(
                        {requirement_key(r) for r in decision["requirements"] if not r.get("requirement_id", "").startswith("comfort:")},
                        {requirement_key(r) for r in label["requirements"]})):
                        scene_values[f"requirement_{suffix}"].append(count)
                action = label.get("action_class")
                if action is not None:
                    predicted_action = "bypass" if decision["choice"] in {"bypass_left", "bypass_right"} else decision["choice"]
                    scene_values["action_class_agreement_proxy"].append(float(predicted_action == action))
                judgments = label.get("acceptable_routes", {})
                selected = judgments.get(decision["choice"])
                if selected is not None:
                    scene_values["selected_acceptability"].append(float(selected))
                route_costs = {score["path"]: score["route_effort"] for score in decision["scores"]}
                moving = {route: judgments.get(route) for route in route_costs}
                preferred = decision.get("interpretation") or {}
                preferred_route = preferred.get("preferred_route")
                if preferred_route in (route_costs.keys() | {"wait"}) and judgments.get(preferred_route) is True:
                    scene_values["preference_satisfaction_given_acceptable_preference"].append(float(decision["choice"] == preferred_route))
                accepted_costs = [route_costs[r] for r, ok in moving.items() if ok is True and r in route_costs]
                if accepted_costs and decision["choice"] in route_costs and selected is True:
                    units = decision.get("effort_units", "unspecified")
                    scene_values[f"extra_route_effort_vs_known_acceptable_minimum_{units}"].append(
                        route_costs[decision["choice"]] - min(accepted_costs))
                if decision["choice"] == "wait" and any(v is True for v in moving.values()):
                    scene_values["unnecessary_wait_rate_given_wait"].append(1.0)
                elif decision["choice"] == "wait" and moving and all(v is not None for v in moving.values()):
                    scene_values["unnecessary_wait_rate_given_wait"].append(0.0)
                # Binary checker predicts rejection. Missing/uncertain human labels are excluded.
                rejection_counts = Counter()
                for route, accepted in moving.items():
                    if accepted is None:
                        continue
                    rejected = route not in decision["eligible_candidates"]
                    rejection_counts["tp"] += int(rejected and not accepted)
                    rejection_counts["fp"] += int(rejected and accepted)
                    rejection_counts["fn"] += int(not rejected and not accepted)
                if any(value is not None for value in moving.values()):
                    for suffix in ("tp", "fp", "fn"):
                        scene_values[f"rejection_{suffix}"].append(rejection_counts[suffix])
                review = label.get("explanation_reviews", {}).get(method, {})
                for field in ("context_supported", "trace_consistent", "unsupported_claim"):
                    if type(review.get(field)) is bool:
                        scene_values[field].append(float(review[field]))
                for question in label.get("qa", []):
                    if question.get("answer") is not None:
                        category = question["category"]
                        prediction = decision.get("qa_answers", {}).get(question["id"])
                        scene_values[f"qa_{category}_accuracy"].append(float(type(prediction) is type(question["answer"]) and prediction == question["answer"]))
                if label.get("caption_references"):
                    caption_refs.extend(label["caption_references"])
                if label.get("explanation_references"):
                    explanation_refs.extend(label["explanation_references"])
            if caption_refs:
                captions.append((decision["context"]["caption"], list(dict.fromkeys(caption_refs))))
            if explanation_refs:
                explanations.append((decision["context"]["explanation"], list(dict.fromkeys(explanation_refs))))
            for review_row in reviews_by_sample[decision["sample_id"]]:
                review = review_row.get("explanation_reviews", {}).get(method, {})
                for field in ("context_supported", "trace_consistent", "unsupported_claim"):
                    if type(review.get(field)) is bool:
                        scene_values[field].append(float(review[field]))
            for name, values in scene_values.items():
                qa[name].append(statistics.mean(values))
        report = {"unique_source_scenes": len({r.get("source_sample_id", r["sample_id"]) for r in decisions if r["method"] == method}), "coverage": dict(sums), "metrics": {k: {"value": statistics.mean(v), "n_scenes": len(v)} for k, v in qa.items()}}
        for prefix in ("existence", "participant", "group", "requirement", "rejection"):
            counts = [sum(qa.get(f"{prefix}_{suffix}", [])) for suffix in ("tp", "fp", "fn")]
            report[prefix] = prf(*counts)
        report["language"] = {}
        for field, pairs in (("caption", captions), ("explanation", explanations)):
            key = digest(pairs)
            if key not in language_cache:
                language_cache[key] = language_metrics(pairs, language, bert_model)
            report["language"][field] = language_cache[key]
        reports[method] = report
    # Pairwise agreement over all known route judgments. Kappa corrects chance agreement.
    comparisons = []
    for annotations in by_sample.values():
        for i, first in enumerate(annotations):
            for second in annotations[i + 1:]:
                for route in ROUTES:
                    a, b = first.get("acceptable_routes", {}).get(route), second.get("acceptable_routes", {}).get(route)
                    if type(a) is bool and type(b) is bool:
                        comparisons.append((a, b))
    agreement = None
    kappa = None
    if comparisons:
        agreement = statistics.mean(a == b for a, b in comparisons)
        pa, pb = (statistics.mean(pair[i] for pair in comparisons) for i in (0, 1))
        pe = pa * pb + (1 - pa) * (1 - pb)
        kappa = (agreement - pe) / (1 - pe) if pe < 1 else None
    write_json(output, {"schema": SCHEMA, "methods": reports, "annotation_rows": len(labels),
        "labeled_scenes": len(by_sample), "route_agreement": agreement, "pooled_pairwise_kappa": kappa,
        "agreement_pairs": len(comparisons), "decisions_sha256": file_digest(decisions_path),
        "labels_sha256": file_digest(labels_path), "reviews_sha256": file_digest(reviews_path) if reviews_path else None, "unit": "scene, averaging available reference judgments",
        "reference_provenance": sorted({r["provenance"] for r in labels}), "warning": "Reference source is declared, not certified. Dataset agreement is not independent social validity."})


def language_metrics(pairs: list, enabled: bool, bert_model: str | None) -> dict:
    if not pairs:
        return {"n": 0, "status": "no_reference_text"}
    if not enabled:
        return {"n": len(pairs), "status": "disabled_use_language_flag"}
    from nltk.translate.bleu_score import corpus_bleu, modified_precision
    from nltk.translate.meteor_score import meteor_score
    from rouge_score.rouge_scorer import RougeScorer
    # Explicit resource error is preferable to silently using a different metric.
    references = [[r.split() for r in refs] for _, refs in pairs]
    hypotheses = [p.split() for p, _ in pairs]
    bleu = {f"bleu{n}": (corpus_bleu(references, hypotheses, weights=(1 / n,) * n)
                         if any(modified_precision(refs, hyp, n).numerator for refs, hyp in zip(references, hypotheses)) else 0.0)
            for n in range(1, 5)}
    meteor = statistics.mean(max(meteor_score([r.split()], p.split()) for r in refs) for p, refs in pairs)
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    rouge = statistics.mean(max(scorer.score(r, p)["rougeL"].fmeasure for r in refs) for p, refs in pairs)
    result = {"n": len(pairs), **bleu, "meteor": meteor, "rougeL_f1": rouge,
              "implementation": "NLTK corpus BLEU unsmoothed, METEOR best reference, rouge-score best reference"}
    if bert_model:
        from bert_score import score
        from transformers import AutoConfig
        layers = AutoConfig.from_pretrained(bert_model, local_files_only=True).num_hidden_layers
        flattened = [(p, r, i) for i, (p, refs) in enumerate(pairs) for r in refs]
        _, _, f = score([p for p, _, _ in flattened], [r for _, r, _ in flattened],
                        model_type=bert_model, num_layers=layers, verbose=False)
        best = defaultdict(list)
        for (_, _, i), value in zip(flattened, f.tolist()):
            best[i].append(value)
        result["bertscore_f1"] = statistics.mean(max(values) for values in best.values())
        result["bert_model"] = bert_model
    return result


def instruction_suite(source: Path, output: Path) -> None:
    cases = read_jsonl(source)
    rows = []
    for case in cases:
        start = time.perf_counter()
        try:
            prediction = interpret_preference(case["instruction"], NavigationProfile())
            error = None
        except ValueError as exc:
            prediction, error = None, str(exc)
        expected = case["expected"]
        matched = prediction is None if expected is None else prediction is not None and all(prediction.get(k) == v for k, v in expected.items())
        rows.append({**case, "prediction": prediction, "error": error, "exact_supported_fields": matched,
                     "latency_s": time.perf_counter() - start})
    write_json(output, {"n": len(rows), "accuracy": statistics.mean(r["exact_supported_fields"] for r in rows),
                        "scope": "Authored parser contract cases, not a language generalization result", "cases": rows})



def expand_instructions(source: Path, cases_path: Path, output: Path, limit: int | None) -> None:
    rows = read_jsonl(source)
    if limit is not None:
        rows = rows[:limit]
    cases = read_jsonl(cases_path)
    expanded = []
    for row in rows:
        for case in cases:
            trial = {**row, "source_sample_id": row["sample_id"], "instruction_id": case["id"],
                     "sample_id": row["sample_id"] + ":" + case["id"], "instruction": case["instruction"]}
            trial["scene"] = {**row["scene"], "sample_id": trial["sample_id"]}
            if row.get("image"):
                trial["image"] = str((source.parent / row["image"]).resolve())
            # Expected interpretations stay in the case file and never enter prompts.
            trial.pop("personalization", None)
            trial.pop("personalization_error", None)
            expanded.append(trial)
    write_jsonl(output, expanded)



def compare_instructions(first: Path, second: Path, cases_path: Path, output: Path) -> None:
    cases = {c["id"]: c for c in read_jsonl(cases_path)}
    def selected(path):
        rows = [r for r in read_jsonl(path) if r["method"] == "strict_personalized"]
        if len({r["sample_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate instruction trial")
        return {r["sample_id"]: r for r in rows}
    a, b = selected(first), selected(second)
    if a.keys() != b.keys():
        raise ValueError("Interpreter runs must contain the same trials")
    match_fields = ("source_sample_id", "instruction_id", "instruction", "context", "context_source")
    for key, first_trial in a.items():
        second_trial = b[key]
        if any(first_trial.get(field) != second_trial.get(field) for field in match_fields):
            raise ValueError(f"Interpreter runs have different context or instructions for {key}")
        if [(s["path"], s["route_effort"], s["spatial_evidence"]) for s in first_trial["scores"]] != [
                (s["path"], s["route_effort"], s["spatial_evidence"]) for s in second_trial["scores"]]:
            raise ValueError(f"Interpreter runs have different candidates or geometry for {key}")
    reports = {}
    for name, rows in (("deterministic", a), ("vlm", b)):
        by_instruction = defaultdict(list)
        latencies = []
        for key, row in rows.items():
            case = cases[row["instruction_id"]]
            expected = case["expected"]
            prediction = row["interpretation"]
            correct = prediction is None and row.get("instruction_status") == "rejected" if expected is None else prediction is not None and all(prediction.get(k) == v for k, v in expected.items())
            by_instruction[row["instruction_id"]].append(correct)
            if row.get("interpretation_latency_s") is not None:
                latencies.append(row["interpretation_latency_s"])
        reports[name] = {"trials": len(rows), "unique_source_scenes": len({r["source_sample_id"] for r in rows.values()}),
            "per_instruction_accuracy": {k: statistics.mean(v) for k, v in by_instruction.items()},
            "instruction_status_counts": dict(Counter(row["instruction_status"] for row in rows.values())),
            "macro_instruction_accuracy": statistics.mean(statistics.mean(v) for v in by_instruction.values()) if by_instruction else None,
            "mean_interpretation_latency_s": statistics.mean(latencies) if latencies else None}
    write_json(output, {"interpreters": reports,
        "route_agreement": statistics.mean(a[k]["choice"] == b[k]["choice"] for k in a) if a else None,
        "profile_agreement": statistics.mean(all((a[k].get("interpretation") or {}).get(f) == (b[k].get("interpretation") or {}).get(f)
             for f in ("preferred_route", "personal_space_buffer_bands", "interaction_space_buffer_bands")) for k in a) if a else None,
        "scope": "Repeated instructions are paired trials. Independent scene count is reported separately."})



def review_kit(decisions: Path, output: Path) -> None:
    grouped = {}
    for decision in read_jsonl(decisions):
        row = grouped.setdefault(decision["sample_id"], {"sample_id": decision["sample_id"],
            "annotator_id": "", "provenance": "human", "explanation_reviews": {}, "display": {}})
        method = decision["method"]
        row["explanation_reviews"][method] = {"context_supported": None, "trace_consistent": None, "unsupported_claim": None}
        row["display"][method] = {k: decision[k] for k in
            ("context", "trace_explanation", "choice", "eligible_candidates", "requirements", "scores")}
    write_jsonl(output, list(grouped.values()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export-snei")
    export.add_argument("--parquet", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--limit", type=int)
    infer = commands.add_parser("infer")
    infer.add_argument("--scenes", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--model-path", type=Path, required=True)
    infer.add_argument("--reuse-context", action="store_true", help="hold context fixed for matched interpreter comparison")
    infer.add_argument("--backend", help="Python module:factory implementing the documented model contract")
    run = commands.add_parser("run")
    run.add_argument("--scenes", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--profile", type=Path)
    run.add_argument("--library", type=Path, default=DEFAULT_REQUIREMENT_LIBRARY)
    run.add_argument("--interpreter", choices=("deterministic", "vlm"), default="deterministic")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--decisions", type=Path, required=True)
    evaluation.add_argument("--labels", type=Path, required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--language", action="store_true")
    evaluation.add_argument("--bert-model")
    evaluation.add_argument("--reviews", type=Path)
    instructions = commands.add_parser("instructions")
    instructions.add_argument("--cases", type=Path, required=True)
    instructions.add_argument("--output", type=Path, required=True)
    expand = commands.add_parser("expand-instructions")
    expand.add_argument("--scenes", type=Path, required=True)
    expand.add_argument("--cases", type=Path, required=True)
    expand.add_argument("--output", type=Path, required=True)
    expand.add_argument("--limit", type=int)
    comparison = commands.add_parser("compare-instructions")
    comparison.add_argument("--deterministic", type=Path, required=True)
    comparison.add_argument("--vlm", type=Path, required=True)
    comparison.add_argument("--cases", type=Path, required=True)
    comparison.add_argument("--output", type=Path, required=True)
    review = commands.add_parser("review-kit")
    review.add_argument("--decisions", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "export-snei":
        if args.limit is not None and args.limit <= 0:
            parser.error("limit must be positive")
        export_snei(args.parquet, args.output, args.limit)
    elif args.command == "infer":
        infer_context(args.scenes, args.output, args.model_path, args.backend, args.reuse_context)
    elif args.command == "run":
        run_study(args.scenes, args.output, load_navigation_profile(args.profile) if args.profile else NavigationProfile(), args.library, args.interpreter)
    elif args.command == "evaluate":
        evaluate(args.decisions, args.labels, args.output, args.language, args.bert_model, args.reviews)
    elif args.command == "review-kit":
        review_kit(args.decisions, args.output)
    elif args.command == "compare-instructions":
        compare_instructions(args.deterministic, args.vlm, args.cases, args.output)
    elif args.command == "expand-instructions":
        expand_instructions(args.scenes, args.cases, args.output, args.limit)
    else:
        instruction_suite(args.cases, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
