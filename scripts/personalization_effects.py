"""Measure paired preference effects under fixed cached scene understanding."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from ads_nav.grounding import DEFAULT_REQUIREMENT_LIBRARY
from ads_nav.profile import load_navigation_profile
from ads_nav.study import read_jsonl, run_study, write_json, write_jsonl

REQUESTS = {
    "route": "I prefer right",
    "route_left": "I prefer left",
    "comfort": "Give people more space",
    "combined": "I prefer right and give people more space",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = load_navigation_profile(Path("configs/balanced.json"))
    source = args.output / "preference_inputs.jsonl"
    inputs = []
    for row in read_jsonl(args.context):
        for condition, request in REQUESTS.items():
            trial_id = f'{row["sample_id"]}:{condition}'
            inputs.append({**row, "sample_id": trial_id, "source_sample_id": row["sample_id"],
                           "scene": {**row["scene"], "sample_id": trial_id},
                           "instruction": request, "instruction_id": condition})
    write_jsonl(source, inputs)
    folder = args.output / "preference_effects"
    run_study(source, folder, profile, DEFAULT_REQUIREMENT_LIBRARY, methods=("strict", "strict_personalized"))
    pairs = defaultdict(dict)
    for row in read_jsonl(folder / "decisions.jsonl"):
        pairs[row["sample_id"]][row["method"]] = row
    counts = defaultdict(Counter)
    changes = defaultdict(Counter)
    for pair in pairs.values():
        neutral, adapted = pair["strict"], pair["strict_personalized"]
        condition = adapted["instruction_id"]
        if adapted["instruction_status"] != "interpreted":
            raise ValueError(f"Expected a valid instruction for {condition}")
        eligible = adapted["eligible_candidates"]
        if eligible != neutral["eligible_candidates"]:
            raise ValueError("Personalization changed a fixed core eligibility decision")
        changed = adapted["choice"] != neutral["choice"]
        requested = adapted["interpretation"]["preferred_route"]
        counts[condition].update({
            "trials": 1,
            "multiple_choices": int(len(eligible) > 1),
            "changed_choice": int(changed),
            "changes_with_multiple_choices": int(changed and len(eligible) > 1),
            "right_eligible": int("bypass_right" in eligible),
            "right_selected_when_eligible": int("bypass_right" in eligible and adapted["choice"] == "bypass_right"),
            "requested_side_eligible": int(requested in eligible),
            "neutral_requested_side_selected": int(requested in eligible and neutral["choice"] == requested),
            "requested_side_selected": int(requested in eligible and adapted["choice"] == requested),
            "added_waits": int(adapted["choice"] == "wait" and neutral["choice"] != "wait"),
        })
        if changed:
            changes[condition][f'{neutral["choice"]} to {adapted["choice"]}'] += 1
    write_json(folder / "summary.json", {"counts": counts, "transitions": changes, "requests": REQUESTS,
        "scope": "Paired planner behavior on shared cached context, without preference ratings."})


if __name__ == "__main__":
    main()
