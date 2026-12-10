from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from ads_nav.dataset import CONFIG_FILES, DATASET_REVISION
from ads_nav.experiment import run_experiment
from ads_nav.feedback import record_route_feedback
from ads_nav.grounding import DEFAULT_REQUIREMENT_LIBRARY
from ads_nav.personalization import DEFAULT_TRACE_FILE, personalize_saved_scene
from ads_nav.profile import load_navigation_profile
from ads_nav.vision import DEFAULT_MODEL_PATH, MODEL_ID, MODEL_REVISION
from ads_nav.vlm_experiment import run_local_vlm_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ads-social-nav",
        description="Run local VLM and explicit social-requirement SNEI experiments.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run",
        help="run the local VLM and all navigation comparisons (no paid API)",
    )
    run.add_argument("--config", choices=sorted(CONFIG_FILES), default="batch2")
    run.add_argument("--revision", default=DATASET_REVISION, help="pinned SNEI revision")
    run.add_argument("--model-revision", default=MODEL_REVISION)
    run.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help=(
            "local model directory (defaults to the in-project snapshot when present: "
            f"{DEFAULT_MODEL_PATH})"
        ),
    )
    run.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    run.add_argument("--output-dir", type=Path)
    run.add_argument("--parquet", type=Path, help="use a local Parquet file instead of downloading")
    run.add_argument("--offline", action="store_true", help="require locally cached model weights")
    default_profile = Path(__file__).resolve().parents[2] / "configs" / "balanced.json"
    if not default_profile.is_file():
        default_profile = Path(__file__).parent / "resources" / "balanced.json"
    run.add_argument(
        "--profile",
        type=Path,
        default=default_profile,
        help="JSON file controlling comfort/risk trade-offs",
    )
    run.add_argument(
        "--requirements-library",
        type=Path,
        default=DEFAULT_REQUIREMENT_LIBRARY,
        help="versioned JSON social-requirement library",
    )
    run.add_argument(
        "--limit",
        type=int,
        help="process only the first N rows (for smoke tests)",
    )

    rules = commands.add_parser(
        "run-rules",
        help="run the legacy annotation-driven deterministic baselines without a VLM",
    )
    rules.add_argument("--config", choices=sorted(CONFIG_FILES), default="batch2")
    rules.add_argument("--revision", default=DATASET_REVISION)
    rules.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    rules.add_argument("--output-dir", type=Path)
    rules.add_argument("--parquet", type=Path)
    rules.add_argument("--limit", type=int)
    rules.add_argument(
        "--requirements-library",
        type=Path,
        default=DEFAULT_REQUIREMENT_LIBRARY,
        help="versioned JSON social-requirement library",
    )

    feedback = commands.add_parser(
        "feedback",
        help="record a preferred route and update a personalized profile",
    )
    feedback.add_argument("--prediction-file", type=Path, required=True)
    feedback.add_argument("--row-index", type=int, required=True)
    feedback.add_argument(
        "--preferred-route",
        choices=("straight", "bypass_left", "bypass_right", "wait"),
        required=True,
    )
    feedback.add_argument("--profile", type=Path, required=True)
    feedback.add_argument(
        "--feedback-log",
        type=Path,
        default=Path("data/feedback.jsonl"),
    )

    personalize = commands.add_parser(
        "personalize",
        help="apply a supported natural-language preference and replan a saved scene",
    )
    personalize.add_argument("--prediction-file", type=Path, required=True)
    personalize.add_argument("--row-index", type=int, required=True)
    personalize.add_argument(
        "--instruction",
        required=True,
        help='for example "I prefer the right route and give people more space"',
    )
    personalize.add_argument(
        "--mode",
        choices=("deterministic", "vlm"),
        default="deterministic",
        help="interpret with the bounded local parser or the local VLM",
    )
    personalize.add_argument("--profile", type=Path, required=True)
    personalize.add_argument(
        "--parquet",
        type=Path,
        help="local SNEI Parquet file (required for --mode vlm)",
    )
    personalize.add_argument("--model-path", type=Path, default=None)
    personalize.add_argument("--model-revision", default=MODEL_REVISION)
    personalize.add_argument(
        "--offline", action="store_true", help="require locally cached model weights"
    )
    personalize.add_argument(
        "--trace-file",
        type=Path,
        default=DEFAULT_TRACE_FILE,
        help=f"append-only personalization trace (default: {DEFAULT_TRACE_FILE})",
    )
    personalize.add_argument(
        "--requirements-library",
        type=Path,
        default=DEFAULT_REQUIREMENT_LIBRARY,
        help="versioned JSON social-requirement library",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        output_dir = args.output_dir or Path("results") / f"qwen2_vl_7b_snei_{args.config}"
        result = run_local_vlm_experiment(
            config=args.config,
            output_dir=output_dir,
            data_dir=args.data_dir,
            revision=args.revision,
            parquet_path=args.parquet,
            limit=args.limit,
            model_revision=args.model_revision,
            model_path=args.model_path,
            offline=args.offline,
            profile=load_navigation_profile(args.profile),
            requirement_library=args.requirements_library,
        )
        summary = {
            "output_dir": result["output_dir"],
            "report": result["report"],
            "model_id": result["manifest"]["model_id"],
            "model_source": result["manifest"]["model_source"],
            "model_path": result["manifest"]["model_path"],
            "device": result["manifest"]["device"],
            "valid_scenes": result["metrics"]["valid_scenes"],
            "interaction_f1": result["metrics"]["interaction_recognition"]["f1"],
            "direct_vlm_action_macro_f1": result["metrics"][
                "method_action_intention_metrics"
            ]["direct_vlm"]["macro_f1"],
            "explicit_requirement_action_macro_f1": result["metrics"][
                "method_action_intention_metrics"
            ]["explicit_requirement_vlm"]["macro_f1"],
            "risk_aware_action_macro_f1": result["metrics"][
                "method_action_intention_metrics"
            ]["risk_aware_vlm"]["macro_f1"],
            "navigation_profile": result["manifest"]["navigation_profile"],
        }
    elif args.command == "run-rules":
        output_dir = args.output_dir or Path("results") / f"rules_snei_{args.config}"
        result = run_experiment(
            config=args.config,
            output_dir=output_dir,
            data_dir=args.data_dir,
            revision=args.revision,
            parquet_path=args.parquet,
            limit=args.limit,
            requirement_library=args.requirements_library,
        )
        summary = {
            "output_dir": result["output_dir"],
            "report": result["report"],
            "model_id": None,
            "valid_scenes": result["metrics"]["valid_scenes"],
            "proposed_action_macro_f1": result["metrics"][
                "method_action_intention_metrics"
            ]["proposed"]["macro_f1"],
        }
    elif args.command == "feedback":
        result = record_route_feedback(
            prediction_file=args.prediction_file,
            row_index=args.row_index,
            preferred_route=args.preferred_route,
            profile_path=args.profile,
            feedback_log=args.feedback_log,
        )
        summary = {
            "sample_id": result["feedback"]["sample_id"],
            "previous_route": result["feedback"]["previous_route"],
            "preferred_route": result["feedback"]["preferred_route"],
            "context_key": result["feedback"]["context_key"],
            "profile": result["profile"],
            "feedback_log": result["feedback_log"],
        }
    else:
        result = personalize_saved_scene(
            prediction_file=args.prediction_file,
            row_index=args.row_index,
            instruction=args.instruction,
            profile_path=args.profile,
            trace_file=args.trace_file,
            requirement_library=args.requirements_library,
            mode=args.mode,
            parquet_path=args.parquet,
            model_path=args.model_path,
            model_revision=args.model_revision,
            offline=args.offline,
        )
        summary = result
    print(json.dumps(summary, indent=2))
    return 0
