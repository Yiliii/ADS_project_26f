import json
from dataclasses import asdict, replace
from pathlib import Path
import tempfile

import pytest

from ads_nav.dataset import _distance_band, parse_scene, engagement_state
from ads_nav.grounding import infer_requirements
from ads_nav.personalization import interpret_preference
from ads_nav.planning import (_route_occupies, assess_path, default_paths,
                              score_risk_aware_paths, choose_risk_aware_path)
from ads_nav.profile import NavigationProfile
from ads_nav.study import (evaluate, run_study, scene_from_dict, write_jsonl,
                           DEFAULT_REQUIREMENT_LIBRARY, SCHEMA)
from ads_nav.types import Agent, CandidatePath, Point, Requirement, Scene
from ads_nav.vision import parse_structured_response, ModelOutputError


def relative_scene(sector="In Front", distance="1.5-3"):
    return parse_scene(json.dumps({"Agents": {"Agent1": {
        "PositionToRobot": {"EgocentricSpatialTerms": sector},
        "ProximityToRobot": {"DistanceRanges": distance},
        "Interaction Orientation": {"Engagement Type": "Conversing"}}}}), 0)


@pytest.mark.parametrize("text,expected", [(">0.5", "unknown"), ("<4", "unknown"),
    (">3", "far"), ("<1", "near"), ("1.5-3", "medium"), ("0.5-2", "unknown"),
    ("3-8", "far"), ("8-3", "unknown"), ("5", "far"), ("", "unknown")])
def test_interval_parsing(text, expected):
    assert _distance_band(text, "") == expected


@pytest.mark.parametrize("label,state", [("Not Engaging (Individuals not directly facing anyone)", False),
    ("Group Interaction (Three or more individuals in a circle or semi-circle)", True),
    ("Side-by-Side Conversation (Two individuals walking and talking side by side)", True),
    ("Maybe related", None), ("", None)])
def test_explicit_engagement_vocabulary(label, state):
    assert engagement_state(label) is state


def test_missing_position_retains_agent():
    scene = parse_scene(json.dumps({"Agents": {"Agent1": {"Type": "Single Human"}}}), 0)
    assert len(scene.agents) == 1
    assert scene.agents[0].relative_position is None


@pytest.mark.parametrize("band", ["near", "medium", "far"])
@pytest.mark.parametrize("sector,lane", [("front", "center"), ("front_left", "left"),
    ("front_right", "right"), ("rear", None), ("rear_left", None), ("rear_right", None),
    ("left", None), ("right", None)])
def test_route_occupancy_table(band, sector, lane):
    for path in default_paths(relative=True):
        assert _route_occupies(path, sector, band) == (path.relative_lane == lane)


def test_scene_boolean_does_not_create_participant_relationships():
    scene = relative_scene()
    agents = tuple(replace(scene.agents[0], agent_id=f"Agent{i}") for i in range(4))
    scene = replace(scene, agents=agents)
    assert not any(r.kind == "interaction_space" for r in infer_requirements(scene, active_interaction=True))
    groups = [{"type": "conversation", "participants": ["Agent0", "Agent1"], "uncertain": False}]
    requirements = infer_requirements(scene, active_interaction=True, interactions=groups + groups)
    assert [r.participant_ids for r in requirements if r.kind == "interaction_space"] == [("Agent0", "Agent1")]


def test_uncertain_groups_do_not_become_hard_relationships():
    scene = relative_scene()
    scene = replace(scene, agents=(scene.agents[0], replace(scene.agents[0], agent_id="Agent2")))
    rules = infer_requirements(scene, active_interaction=True,
        interactions=[{"type": "conversation", "participants": ["Agent1", "Agent2"], "uncertain": True}])
    assert not any(r.kind == "interaction_space" for r in rules)


@pytest.mark.parametrize("sector", ["In Front", "In Front Left", "In Front Right"])
@pytest.mark.parametrize("distance", ["0.5-1.5", "1.5-3", ">3"])
def test_buffer_increase_cannot_restore_eligibility(sector, distance):
    scene = relative_scene(sector, distance)
    sets = []
    for buffer in range(3):
        requirements = infer_requirements(scene, profile=NavigationProfile(personal_space_buffer_bands=buffer))
        sets.append({p.name for p in default_paths(relative=True) if assess_path(scene, p, requirements, "proposed").accepted})
    assert sets[2] <= sets[1] <= sets[0]


def test_hard_constraint_cannot_be_overridden_by_large_preference():
    scene = Scene("test", "", "Low", "", "", ())
    paths = default_paths()
    rule = Requirement("hard", "personal_space", (), center=Point(0, 3), radius=3)
    profile = NavigationProfile(user_feedback_weight=1000, preferred_routes={"|low": "straight"})
    assert choose_risk_aware_path(scene, paths, (rule,), profile=profile) == "wait"
    soft_scores = score_risk_aware_paths(scene, paths, (rule,), profile=profile, enforce_hard=False)
    assert any(row["eligible"] for row in soft_scores)
    assert all(not row["eligible"] for row in score_risk_aware_paths(scene, paths, (rule,), profile=profile))


def test_duplicate_relative_regions_do_not_multiply_soft_cost():
    scene = relative_scene()
    path = default_paths(relative=True)[0]
    rule = Requirement("a", "interaction_space", (), relative_cells=(("front", "medium"),))
    a = score_risk_aware_paths(scene, (path,), (rule,), enforce_hard=False)[0]
    b = score_risk_aware_paths(scene, (path,), (rule, replace(rule, requirement_id="b")), enforce_hard=False)[0]
    assert a["social_cost"] == b["social_cost"]


def test_sparse_path_crossing_viewing_cone_is_detected():
    path = CandidatePath("cross", (Point(-1, 1), Point(1, 1)), 2)
    rule = Requirement("view", "viewing_region", (), center=Point(0, 0),
                       direction=Point(0, 1), max_range=2, half_angle_degrees=10)
    assert not assess_path(Scene("test", "", "", "", "", ()), path, (rule,), "proposed").accepted


def test_touching_space_boundary_is_rejected():
    path = CandidatePath("boundary", (Point(0, 0), Point(0, 2)), 2)
    rule = Requirement("boundary", "personal_space", (), center=Point(1, 1), radius=1)
    assert not assess_path(Scene("test", "", "", "", "", ()), path, (rule,), "proposed").accepted


def context():
    return {"active_group": False, "interaction_type": "independent_people", "people_count": 0,
            "interactions": [], "caption": "The route is empty.", "explanation": "There are no visible people."}


@pytest.mark.parametrize("mutation", [lambda c: c.update(people_count=True),
    lambda c: c.update(active_group="yes"),
    lambda c: c.update(interactions=[{"type":"conversation", "participants":["bad"], "uncertain": False}]),
    lambda c: c.update(interactions=[{"type":"conversation", "participants":[], "uncertain": False}])])
def test_structured_context_rejects_invalid_claims(mutation):
    c = context()
    mutation(c)
    with pytest.raises(ModelOutputError):
        parse_structured_response(json.dumps(c), set())


@pytest.mark.parametrize("instruction", ["I prefer left unless someone is there", "I do not prefer left",
    "I prefer left and right", "Give more and less space", "Prefer right if possible"])
def test_unsupported_instructions_are_rejected(instruction):
    with pytest.raises(ValueError):
        interpret_preference(instruction, NavigationProfile())


def test_portable_pipeline_preserves_multiple_options_and_personalization(tmp_path):
    scene = Scene("open", "", "Low", "", "", (), metadata={"spatial_representation":"qualitative_relative"})
    row = {"schema":SCHEMA, "sample_id":"open", "scene":asdict(scene), "context":context(),
           "context_source":"authored_fixture", "instruction":"I prefer right"}
    source = tmp_path / "scenes.jsonl"
    write_jsonl(source, [row])
    run_study(source, tmp_path / "out", NavigationProfile(), DEFAULT_REQUIREMENT_LIBRARY)
    decisions = [json.loads(l) for l in (tmp_path / "out/decisions.jsonl").read_text().splitlines()]
    strict = next(r for r in decisions if r["method"] == "strict")
    personalized = next(r for r in decisions if r["method"] == "strict_personalized")
    assert strict["choice"] == "straight"
    assert personalized["choice"] == "bypass_right"
    assert len(strict["eligible_candidates"]) == 3
    assert strict["eligible_candidates"] == personalized["eligible_candidates"]
    labels = tmp_path / "labels.jsonl"
    write_jsonl(labels, [{"sample_id":"open", "annotator_id":"test_reviewer", "provenance":"human",
        "acceptable_routes":{"straight":True,"bypass_left":True,"bypass_right":True,"wait":False},
        "groups":[],"requirements":[],"interaction_exists":False}])
    output = tmp_path / "metrics.json"
    evaluate(tmp_path / "out/decisions.jsonl", labels, output)
    report = json.loads(output.read_text())
    assert report["methods"]["strict_personalized"]["metrics"]["selected_acceptability"]["value"] == 1
    assert report["methods"]["strict"]["group"]["f1"] is None
    # Synthetic test labels exercise the evaluator, they are never research results.


def test_adapter_rejects_mixed_geometry():
    scene = asdict(relative_scene())
    scene["agents"][0]["position"] = {"x":0,"y":1}
    with pytest.raises(ValueError):
        scene_from_dict(scene)


def test_relative_obstacles_do_not_enter_metric_coordinate_field():
    scene = parse_scene(json.dumps({"Obstacles":{"Obstacle1":{
        "PositionToRobot":{"EgocentricSpatialTerms":"In Front"},
        "ProximityToRobot":{"DistanceRanges":"1.5-3"}}}}), 0)
    restored = scene_from_dict(asdict(scene))
    assert restored.obstacles == ()
    assert len(restored.relative_obstacles) == 1
    assert not assess_path(restored, default_paths(relative=True)[0], (), "geometry").accepted


def test_resumable_model_adapter_and_instruction_pairing(tmp_path, monkeypatch):
    from ads_nav import vision
    from ads_nav.study import infer_context, expand_instructions, compare_instructions
    class FakeModel:
        calls = 0
        def __init__(self, model_path, offline):
            self.model_source = str(model_path)
            self.model_id = "fixture"
            self.revision = "fixture"
        def predict_context(self, image, roster):
            FakeModel.calls += 1
            return context()
        def interpret_personalization(self, image, instruction, scene_context, profile):
            return {"preferred_route":"bypass_right", "space_target":None,"space_delta":0,
                    "rationale":"Authored fixture response"}
    monkeypatch.setattr(vision, "LocalSocialNavigationVLM", FakeModel)
    scene = Scene("scene", "", "Low", "", "", (), metadata={"spatial_representation":"qualitative_relative"})
    (tmp_path / "image.jpg").write_bytes(b"fixture bytes consumed only by the fake model")
    source = tmp_path / "source.jsonl"
    write_jsonl(source, [{"schema":SCHEMA,"sample_id":"scene","scene":asdict(scene),
        "context":context(),"context_source":"unresolved","image":"image.jpg"}])
    predicted = tmp_path / "predicted.jsonl"
    model_directory = tmp_path / "model"
    model_directory.mkdir()
    infer_context(source, predicted, model_directory)
    infer_context(source, predicted, model_directory)
    assert FakeModel.calls == 1
    cases = tmp_path / "cases.jsonl"
    write_jsonl(cases,[{"id":"right","instruction":"I prefer right","expected":{"preferred_route":"bypass_right"}}])
    expanded = tmp_path / "expanded.jsonl"
    expand_instructions(predicted, cases, expanded, 1)
    inferred = tmp_path / "instructed.jsonl"
    infer_context(expanded, inferred, model_directory, reuse_context=True)
    assert FakeModel.calls == 1
    run_study(inferred, tmp_path / "det", NavigationProfile(), DEFAULT_REQUIREMENT_LIBRARY)
    run_study(inferred, tmp_path / "vlm", NavigationProfile(), DEFAULT_REQUIREMENT_LIBRARY, "vlm")
    compare_instructions(tmp_path / "det/decisions.jsonl", tmp_path / "vlm/decisions.jsonl", cases, tmp_path / "comparison.json")
    report = json.loads((tmp_path / "comparison.json").read_text())
    assert report["profile_agreement"] == 1
    assert report["route_agreement"] == 1


def test_explanation_reviews_are_method_specific(tmp_path):
    from ads_nav.study import review_kit
    scene = Scene("open", "", "Low", "", "", (), metadata={"spatial_representation":"qualitative_relative"})
    source = tmp_path / "source.jsonl"
    write_jsonl(source,[{"schema":SCHEMA,"sample_id":"open","scene":asdict(scene),
                       "context":context(),"context_source":"authored_fixture"}])
    run_study(source,tmp_path / "run",NavigationProfile(),DEFAULT_REQUIREMENT_LIBRARY)
    decisions = tmp_path / "run/decisions.jsonl"
    review_file = tmp_path / "reviews.jsonl"
    review_kit(decisions,review_file)
    review = json.loads(review_file.read_text())
    review['annotator_id'] = 'fixture'
    review['explanation_reviews']['strict']['trace_consistent'] = True
    review['explanation_reviews']['soft_personalized']['trace_consistent'] = False
    write_jsonl(review_file,[review])
    labels = tmp_path / "labels.jsonl"
    write_jsonl(labels,[])
    output = tmp_path / "metrics.json"
    evaluate(decisions,labels,output,reviews_path=review_file)
    report = json.loads(output.read_text())
    assert report['methods']['strict']['metrics']['trace_consistent']['value'] == 1
    assert report['methods']['soft_personalized']['metrics']['trace_consistent']['value'] == 0
    assert 'trace_consistent' not in report['methods']['geometry']['metrics']


def test_metric_explicit_group_excludes_unrelated_group_entity():
    agents = tuple(Agent(str(i), Point(i * .5, 2), "medium", "Human", "Conversing", 1) for i in range(3))
    bystander = Agent("bystander", Point(4, 2), "medium", "Human group", "Conversing", 4)
    scene = Scene("groups", "", "Low", "", "", agents + (bystander,))
    groups = [{"type":"conversation","participants":["0","1","2"],"uncertain":False}]
    rules = infer_requirements(scene,active_interaction=True,interactions=groups)
    social = [r for r in rules if r.kind == "interaction_space"]
    assert len(social) == 3
    assert not any("bystander" in r.participant_ids for r in social)


def test_multiple_photography_groups_preserve_role_pairings():
    agents = (Agent("p1",Point(0,2),"medium","Human","Photographing",1,"photographer"),
              Agent("s1",Point(1,2),"medium","Human","Being photographed",1,"subject"),
              Agent("p2",Point(4,2),"medium","Human","Photographing",1,"photographer"),
              Agent("s2",Point(5,2),"medium","Human","Being photographed",1,"subject"))
    scene = Scene("photos","Photography","Low","","",agents)
    groups = [{"type":"photography","participants":pair,"uncertain":False} for pair in (["p1","s1"],["p2","s2"])]
    rules = infer_requirements(scene,active_interaction=True,interactions=groups)
    assert {r.participant_ids for r in rules if r.kind == "viewing_region"} == {("p1","s1"),("p2","s2")}


def test_authored_comfort_reranks_without_relaxing_core(tmp_path):
    from pathlib import Path
    from ads_nav.grounding import DEFAULT_REQUIREMENT_LIBRARY
    from ads_nav.profile import NavigationProfile
    from ads_nav.study import read_jsonl, run_study
    fixtures = Path(__file__).resolve().parents[1] / "examples" / "scenes.jsonl"
    run_study(fixtures, tmp_path, NavigationProfile(), DEFAULT_REQUIREMENT_LIBRARY)
    decisions = {(r["sample_id"], r["method"]): r for r in read_jsonl(tmp_path / "decisions.jsonl")}
    neutral = decisions["space_buffer", "strict"]
    adapted = decisions["space_buffer", "strict_personalized"]
    assert neutral["eligible_candidates"] == adapted["eligible_candidates"] == ["straight", "bypass_right"]
    assert (neutral["choice"], adapted["choice"]) == ("straight", "bypass_right")
    assert any(r["severity"] == "soft" for r in adapted["requirements"])


def test_compound_request_does_not_drop_an_unsupported_clause():
    import pytest
    from ads_nav.personalization import interpret_preference
    from ads_nav.profile import NavigationProfile
    with pytest.raises(ValueError):
        interpret_preference("I prefer right and play a chime.", NavigationProfile())
