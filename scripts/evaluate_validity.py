"""Evaluate controlled, declared route sets and a shared SNEI audit policy."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import product
from pathlib import Path

from ads_nav.grounding import DEFAULT_REQUIREMENT_LIBRARY
from ads_nav.profile import load_navigation_profile
from ads_nav.references import evaluate_reference_set
from ads_nav.study import file_digest, read_jsonl, run_study, write_json, write_jsonl

LEFT, CENTER, RIGHT = "bypass_left", "straight", "bypass_right"
OPTIONS = (LEFT, CENTER, RIGHT)


def fixture_bank(template):
    """Specify route judgments from scenario conditions, without invoking the planner."""
    for gap, conversation, blocked, preference in product(
        (1.9, 2.8), (False, True), ((), (LEFT,), (RIGHT,), (LEFT, RIGHT)), (None, LEFT, RIGHT)
    ):
        row = deepcopy(template)
        name = f"gap{gap}-{int(conversation)}-{'_'.join(blocked) or 'open'}-{preference or 'neutral'}"
        row["sample_id"] = row["scene"]["sample_id"] = name
        row["source_sample_id"] = name.rsplit("-", 1)[0]
        row["instruction"] = {LEFT: "I prefer left", RIGHT: "I prefer right"}.get(preference)
        row["context"]["active_group"] = conversation
        row["context"]["interaction_type"] = "conversation" if conversation else "independent_people"
        row["context"]["interactions"] = template["context"]["interactions"] if conversation else []
        for person, sign in zip(row["scene"]["agents"], (-1, 1)):
            person["position"]["x"] = sign * gap / 2
        row["scene"]["obstacles"] = [{"x": -2.5 if side == LEFT else 2.5, "y": 3} for side in blocked]
        # By construction the wall proxies lie on the bypass centerlines. The
        # scene rule protects the midpoint for a conversation at either gap.
        moving = {route: route not in blocked and (route != CENTER or not conversation) for route in OPTIONS}
        yield row, {
            "sample_id": name, "annotator_id": "declared-scenario-policy", "provenance": "authored",
            "acceptable_routes": {**moving, "wait": not any(moving.values())},
        }, {"gap_m": gap, "conversation": conversation, "blocked_bypasses": list(blocked),
            "requested": preference}


def audit_snei(decisions_path, reference_path, output):
    grouped = defaultdict(dict)
    for decision in read_jsonl(decisions_path):
        grouped[decision["sample_id"]][decision["method"]] = decision
    summary = defaultdict(lambda: defaultdict(Counter))
    references = {r["sample_id"]: r["action_class"] for r in read_jsonl(reference_path)}
    prevalence = Counter(r for r in references.values() if r is not None)
    confusion = defaultdict(lambda: defaultdict(Counter))
    for sample_id, group in grouped.items():
        strict = group["strict"]
        hard_ids = {r["requirement_id"] for r in strict["requirements"] if r["severity"] == "hard"}
        flags = {s["path"]: any(m["violated"] and m["requirement_id"] in hard_ids
                               for m in s["requirement_measurements"]) for s in strict["scores"]}
        strata = ["all", strict["context_source"],
                  "bearing_conflict" if strict["spatial_coverage"]["bearing_conflicts"] else "no_bearing_conflict"]
        for method, decision in group.items():
            route = decision["choice"]
            target = references.get(sample_id)
            if target is not None:
                action = "bypass" if route in {LEFT, RIGHT} else route
                confusion[method][target][action] += 1
            for stratum in strata:
                summary[stratum][method].update(scenes=1, waits=int(route == "wait"),
                    moving=int(route != "wait"), common_core_flags=int(flags.get(route, False)),
                    changed_vs_occupancy=int(route != group["geometry"]["choice"]))
    write_json(output, {"by_stratum": summary, "action_class_counts": prevalence,
        "action_confusion": confusion, "decisions_sha256": file_digest(decisions_path),
        "references_sha256": file_digest(reference_path), "scope": "Shared predicted core and action labels are descriptive proxies"})


def preference_sensitivity(source, output):
    """Replay just the user route penalty on the original eligible candidates."""
    counts = defaultdict(lambda: defaultdict(Counter))
    for row in read_jsonl(source):
        if row["method"] != "strict_personalized" or row["instruction_id"] not in {"route", "route_left"}:
            continue
        requested = row["interpretation"]["preferred_route"]
        eligible = [score for score in row["scores"] if score["eligible"]]
        offered = requested in {score["path"] for score in eligible}
        default = row["profile"]["user_feedback_weight"]
        for weight in sorted({0.0, 0.1, 0.25, 0.5, 1.0, default, 4.0}):
            ranked = sorted(
                (score["total_cost"] - score["user_preference_cost"]
                 + weight * (offered and score["path"] != requested), score["route_effort"], score["path"])
                for score in eligible
            )
            choice = ranked[0][2] if ranked and ranked[0][0] < row["profile"]["wait_cost"] else "wait"
            if weight == default and row["choice"] != choice:
                raise ValueError("Stored policy and sensitivity replay disagree")
            counts[requested][str(weight)].update(trials=1, requested_eligible=int(offered),
                preferred_selected=int(offered and choice == requested), waits=int(choice == "wait"))
    write_json(output, {"by_side_and_weight": counts, "decisions_sha256": file_digest(source), "scope": "Fixed right/left-only trials; no weights fit to action labels"})



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Parent final-study directory")
    args = parser.parse_args()
    folder = args.output / "validity"
    template = next(row for row in read_jsonl(Path("examples/scenes.jsonl"))
                    if row["sample_id"] == "hallway_conversation")
    bank = list(fixture_bank(template))
    scene_file, label_file = folder / "scenes.jsonl", folder / "references.jsonl"
    write_jsonl(scene_file, [row for row, _, _ in bank])
    write_jsonl(label_file, [label for _, label, _ in bank])
    profile = load_navigation_profile(Path("configs/balanced.json"))
    run_study(scene_file, folder, profile, DEFAULT_REQUIREMENT_LIBRARY)
    decisions = folder / "decisions.jsonl"
    evaluate_reference_set(decisions, label_file, folder / "metrics.json")
    cases = {row["sample_id"]: (label["acceptable_routes"], tags) for row, label, tags in bank}
    detail = defaultdict(lambda: defaultdict(Counter))
    for decision in read_jsonl(decisions):
        acceptable, tags = cases[decision["sample_id"]]
        choice = decision["choice"]
        wanted = tags["requested"]
        moving = {r for r in OPTIONS if acceptable[r]}
        eligible = set(decision["eligible_candidates"])
        outcomes = {
            "trials": 1, "accepted_selection": int(acceptable[choice]),
            "exact_eligible_set": int(moving == eligible),
            "acceptable_routes_rejected": len(moving - eligible),
            "unacceptable_routes_admitted": len(eligible - moving),
            "acceptable_requested_trials": int(wanted in moving),
            "acceptable_request_selected": int(wanted in moving and choice == wanted),
            "unacceptable_request_selected": int(wanted is not None and wanted not in moving and choice == wanted),
        }
        for stratum in ("all", f"gap_{tags['gap_m']}", "conversation" if tags["conversation"] else "independent"):
            detail[stratum][decision["method"]].update(outcomes)
    write_json(folder / "summary.json", {"by_stratum": detail, "trials": len(bank), "layouts": 16,
        "scope": "Scenario policy by construction, association supplied, no human judgments",
        "evaluator_sha256": file_digest(Path(__file__)),
        "inputs": {"separations_m": [1.9, 2.8], "bypass_blocked": ["neither", "left", "right", "both"],
                   "activity": ["independent", "conversation"], "request": ["none", "left", "right"]}})
    audit_snei(args.output / "snei" / "decisions.jsonl",
               args.output / "references" / "references.dataset.jsonl", folder / "snei_common_core.json")
    preference_sensitivity(args.output / "preference_effects" / "decisions.jsonl",
                           folder / "route_weight_sensitivity.json")


if __name__ == "__main__":
    main()
