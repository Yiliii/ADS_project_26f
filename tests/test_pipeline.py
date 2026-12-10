from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ads_nav.dataset import parse_scene
from ads_nav.feedback import record_route_feedback
from ads_nav.grounding import describe_relative_grounding, infer_requirements
from ads_nav.personalization import interpret_preference, personalize_saved_scene
from ads_nav.planning import (
    assess_path,
    choose_path,
    choose_risk_aware_path,
    default_paths,
    make_path,
)
from ads_nav.types import Agent, Point, Requirement, Scene
from ads_nav.controlled import run_controlled_benchmark
from ads_nav.metrics import canonical_action_basic
from ads_nav.profile import NavigationProfile, load_navigation_profile
from ads_nav.vision import (
    ModelOutputError,
    parse_personalization_response,
    parse_prediction,
)
from ads_nav.vlm_experiment import (
    _evaluate_vlm_scene,
    _mark_evaluation_examples,
    _method_prediction_record,
)


class DatasetParsingTests(unittest.TestCase):
    def test_cardinal_position_and_distance_range(self) -> None:
        annotation = {
            "Interaction_Type": "Against Traffic",
            "Context": {"Crowd Density": "Low"},
            "Robot": {"Action Intention": "Move Straight"},
            "Agents": {
                "Agent1": {
                    "PositionToRobot": {
                        "Cardinal": "North West",
                        "EgocentricSpatialTerms": "In Front Left",
                        "ClockPositions": "10 O'Clock",
                        "Degree": "0 Degrees",
                    },
                    "ProximityToRobot": {
                        "QualitativeDescriptors": "Medium",
                        "DistanceRanges": "1.5-3",
                    },
                    "Type": "Single Human",
                    "Interaction Orientation": {"Engagement Type": "Not Engaging"},
                },
                "NumberOfAgents": "1",
            },
        }
        scene = parse_scene(json.dumps(annotation), 7)
        agent = scene.agents[0]
        self.assertIsNone(agent.position)
        self.assertEqual(agent.relative_position.bearing_sector, "front_left")
        self.assertEqual(agent.relative_position.distance_band, "medium")
        self.assertEqual(agent.relative_position.distance_range, "1.5-3")
        self.assertEqual(
            agent.relative_position.selected_bearing_source, "EgocentricSpatialTerms"
        )
        self.assertTrue(agent.relative_position.bearing_conflict)
        self.assertEqual(
            scene.metadata["spatial_representation"], "qualitative_relative"
        )
        self.assertEqual(scene.metadata["row_index"], 7)

    def test_missing_agent_section_is_supported(self) -> None:
        scene = parse_scene('{"Interaction_Type":"With Traffic"}', 3)
        self.assertEqual(scene.agents, ())
        self.assertTrue(scene.metadata["agents_section_missing"])

    def test_navigation_profile_loads_custom_values_and_rejects_bad_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(
                json.dumps(
                    {
                        "profile_name": "custom",
                        "personal_space_buffer_bands": 2,
                        "interaction_space_buffer_bands": 1,
                    }
                ),
                encoding="utf-8",
            )
            profile = load_navigation_profile(path)
            self.assertEqual(profile.profile_name, "custom")
            self.assertEqual(profile.personal_space_buffer_bands, 2)
            self.assertAlmostEqual(
                infer_requirements(
                    Scene(
                        "profile-test",
                        "",
                        "Low",
                        "",
                        "",
                        (
                            Agent(
                                "Agent1",
                                Point(0.0, 2.0),
                                "medium",
                                "Single Human",
                                "Not Engaging",
                                1,
                            ),
                        ),
                    ),
                    active_interaction=False,
                    profile=profile,
                )[0].radius,
                0.95,
            )

            path.write_text(
                json.dumps({"personal_space_buffer_bands": -1}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "integer from 0 to 2"):
                load_navigation_profile(path)

    def test_natural_language_preference_is_structured_and_bounds_checked(self) -> None:
        profile = NavigationProfile()
        intent = interpret_preference(
            "I prefer the right route and give people more space.", profile
        )
        self.assertEqual(intent["preferred_route"], "bypass_right")
        self.assertEqual(intent["personal_space_buffer_bands"], 1)
        self.assertEqual(intent["interaction_space_buffer_bands"], 1)
        group_intent = interpret_preference(
            "Please give groups more space.", profile
        )
        self.assertEqual(group_intent["interaction_space_buffer_bands"], 2)
        with self.assertRaisesRegex(ValueError, "conflicting route preferences"):
            interpret_preference("I prefer the left rather than right route.", profile)
        with self.assertRaisesRegex(ValueError, "Could not map"):
            interpret_preference("Be polite to people.", profile)

    def test_vlm_personalization_interpretation_is_validated(self) -> None:
        result = parse_personalization_response(
            json.dumps(
                {
                    "preferred_route": "bypass_right",
                    "space_target": "personal",
                    "space_delta": 1,
                    "rationale": "The requested route and wider space are recorded.",
                }
            )
        )
        self.assertEqual(result["preferred_route"], "bypass_right")
        self.assertEqual(result["space_target"], "personal")
        self.assertEqual(result["space_delta"], 1)
        with self.assertRaisesRegex(ModelOutputError, "one JSON object"):
            parse_personalization_response("I prefer the right route.")
        with self.assertRaisesRegex(ModelOutputError, "Unsupported VLM route"):
            parse_personalization_response(
                json.dumps(
                    {
                        "preferred_route": "drive_through",
                        "space_target": None,
                        "space_delta": 0,
                        "rationale": "Unsupported route.",
                    }
                )
            )

    def test_vlm_personalization_retries_schema_invalid_responses_twice(self) -> None:
        from io import BytesIO
        from PIL import Image
        from ads_nav.vision import LocalSocialNavigationVLM

        image_buffer = BytesIO()
        Image.new("RGB", (1, 1)).save(image_buffer, format="PNG")
        model = LocalSocialNavigationVLM.__new__(LocalSocialNavigationVLM)
        invalid = json.dumps(
            {
                "preferred_route": "bypass_right",
                "space_target": "personal",
                "space_delta": 0,
                "rationale": "The requested route is preferred.",
            }
        )
        still_invalid = json.dumps(
            {
                "preferred_route": "null",
                "space_target": None,
                "space_delta": 0,
                "rationale": "The requested route is preferred.",
            }
        )
        corrected = json.dumps(
            {
                "preferred_route": "bypass_right",
                "space_target": None,
                "space_delta": 0,
                "rationale": "The requested route is preferred.",
            }
        )
        with patch.object(
            model, "_generate", side_effect=[invalid, still_invalid, corrected]
        ) as generate:
            result = model.interpret_personalization(
                image_buffer.getvalue(), "I prefer right", {}, {}
            )

        self.assertEqual(result["preferred_route"], "bypass_right")
        self.assertIsNone(result["space_target"])
        self.assertEqual(generate.call_count, 3)
        self.assertIn("space_target", generate.call_args_list[1].args[1])
        self.assertIn("unquoted JSON value null", generate.call_args_list[2].args[1])

        no_preference = json.dumps(
            {
                "preferred_route": None,
                "space_target": None,
                "space_delta": 0,
                "rationale": "No supported preference was identified.",
            }
        )
        with patch.object(model, "_generate", return_value=no_preference) as generate:
            with self.assertRaisesRegex(
                ModelOutputError, "did not identify a supported personalization preference"
            ):
                model.interpret_personalization(
                    image_buffer.getvalue(), "Be more considerate", {}, {}
                )
        self.assertEqual(generate.call_count, 1)

    def test_vlm_personalization_replans_and_saves_source_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotation = {
                "Interaction_Type": "With Traffic",
                "Context": {"Crowd Density": "Low"},
                "Agents": {"NumberOfAgents": "0"},
            }
            prediction_path = root / "risk_aware.jsonl"
            prediction_path.write_text(
                json.dumps(
                    {
                        "dataset": {"id": "amir-pyh/SNEI", "row_index": 9},
                        "sample_id": "sample-9",
                        "ground_truth": annotation,
                        "prediction": {
                            "route_choice": "straight",
                            "method": "risk_aware_vlm",
                            "vision_model": {
                                "active_group": False,
                                "active_group_response": "No.",
                                "direct_path_response": "straight",
                            },
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            baseline_record = json.loads(
                prediction_path.read_text(encoding="utf-8").strip()
            )
            baseline_record["prediction"] = {
                "route_choice": "straight",
                "method": "geometry",
            }
            vlm_context_record = json.loads(json.dumps(baseline_record))
            vlm_context_record["prediction"] = {
                "route_choice": "bypass_left",
                "method": "direct_vlm",
                "vision_model": {
                    "active_group": False,
                    "active_group_response": "No.",
                    "direct_path_response": "bypass_left",
                },
            }
            profile_path = root / "profile.json"
            profile_path.write_text(
                json.dumps({"profile_name": "test-user"}), encoding="utf-8"
            )
            trace_path = root / "personalization.jsonl"
            interpreted = {
                "preferred_route": "bypass_right",
                "space_target": "personal",
                "space_delta": 1,
                "rationale": "The instruction requests a right route and more space.",
                "raw_response": '{"validated": true}',
            }
            with (
                patch(
                    "ads_nav.personalization.get_snei_image",
                    return_value=(json.dumps(annotation), b"local-image"),
                ),
                patch("ads_nav.personalization.LocalSocialNavigationVLM") as vlm_class,
            ):
                vlm = vlm_class.return_value
                vlm.model_id = "local-test-model"
                vlm.revision = "test-revision"
                vlm.model_source = "/local/model"
                vlm.device = "cpu"
                vlm.dtype = "float32"
                vlm.interpret_personalization.return_value = interpreted
                result = personalize_saved_scene(
                    prediction_path,
                    9,
                    "Please use the right route and give people more space.",
                    profile_path,
                    trace_path,
                    mode="vlm",
                    parquet_path=root / "input.parquet",
                    offline=True,
                    _record=baseline_record,
                    _vlm_source_record=vlm_context_record,
                    _vlm_source_file=root / "direct_vlm.jsonl",
                    _planning_preference_route="straight",
                )

            self.assertEqual(result["route_choice"], "bypass_right")
            vlm.interpret_personalization.assert_called_once()
            self.assertEqual(
                vlm.interpret_personalization.call_args.kwargs["instruction"],
                "Please use the right route and give people more space.",
            )
            saved_profile = load_navigation_profile(profile_path)
            self.assertEqual(saved_profile.personal_space_buffer_bands, 1)
            self.assertEqual(
                saved_profile.preferred_routes["with traffic|low"], "bypass_right"
            )
            event = json.loads(trace_path.read_text(encoding="utf-8"))
            self.assertEqual(event["input_interpreter"], "vlm")
            self.assertEqual(event["source_prediction"]["method"], "geometry")
            self.assertEqual(
                event["source_prediction"]["vlm_context_source_method"], "direct_vlm"
            )
            self.assertEqual(event["plan"]["planner_preference_route"], "straight")
            self.assertEqual(event["plan"]["planner_preference_source"], "geometry")
            self.assertEqual(event["vlm_interpretation"], interpreted)
            self.assertEqual(event["source_data"]["ground_truth"], annotation)
            self.assertEqual(event["personalization_model"]["model_id"], "local-test-model")
            self.assertEqual(
                event["personalization_model"]["prompt_version"],
                "ads-vlm-personalization-json/1",
            )
            self.assertEqual(
                event["personalization_model"]["generation"]["max_new_tokens"], 180
            )

    def test_natural_language_personalization_replans_and_saves_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotation = {
                "Interaction_Type": "With Traffic",
                "Context": {"Crowd Density": "Low"},
                "Agents": {"NumberOfAgents": "0"},
            }
            prediction_path = root / "risk_aware.jsonl"
            prediction_path.write_text(
                json.dumps(
                    {
                        "dataset": {
                            "id": "amir-pyh/SNEI",
                            "config": "batch2",
                            "row_index": 9,
                            "split": "train",
                            "image_sha256": "abc123",
                        },
                        "sample_id": "sample-9",
                        "ground_truth": annotation,
                        "prediction": {
                            "route_choice": "straight",
                            "method": "risk_aware_vlm",
                            "vision_model": {
                                "active_group": False,
                                "active_group_response": "No.",
                                "direct_path_response": "straight",
                            },
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            profile_path = root / "profile.json"
            profile_path.write_text(
                json.dumps({"profile_name": "test-user"}), encoding="utf-8"
            )
            trace_path = root / "personalization.jsonl"

            result = personalize_saved_scene(
                prediction_path,
                9,
                "I prefer the right route and give people more space.",
                profile_path,
                trace_path,
            )

            self.assertEqual(result["route_choice"], "bypass_right")
            saved_profile = load_navigation_profile(profile_path)
            self.assertEqual(
                saved_profile.preferred_routes["with traffic|low"], "bypass_right"
            )
            self.assertEqual(saved_profile.personal_space_buffer_bands, 1)
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            self.assertEqual(
                trace["event_type"], "natural_language_personalization_and_replan"
            )
            self.assertEqual(trace["sample"]["row_index"], 9)
            self.assertEqual(
                trace["source_data"]["dataset_metadata"]["split"], "train"
            )
            self.assertEqual(
                trace["source_data"]["dataset_metadata"]["image_sha256"], "abc123"
            )
            self.assertEqual(trace["source_data"]["ground_truth"], annotation)
            self.assertEqual(trace["plan"]["route_choice"], "bypass_right")
            self.assertEqual(trace["status"], "accepted")
            self.assertEqual(len(trace["plan"]["candidate_scores"]), 3)
            self.assertFalse(trace["plan"]["physical_clearance_measured"])
            with self.assertRaisesRegex(ValueError, "Could not map"):
                personalize_saved_scene(
                    prediction_path,
                    9,
                    "Be polite to people.",
                    profile_path,
                    trace_path,
                )
            trace_events = [
                json.loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(trace_events), 2)
            self.assertEqual(trace_events[1]["status"], "rejected")
            self.assertEqual(trace_events[1]["instruction"], "Be polite to people.")
            self.assertEqual(trace_events[1]["plan"]["status"], "not_planned")
            self.assertEqual(trace_events[1]["source_data"]["ground_truth"], annotation)

    def test_invalid_json_has_row_context(self) -> None:
        with self.assertRaisesRegex(ValueError, "row 4"):
            parse_scene("{broken", 4)


class GroundingAndPlanningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.left = Agent(
            "Agent1", Point(-0.75, 2.5), "medium", "Single Human", "Not Engaging", 1
        )
        self.right = Agent(
            "Agent2", Point(0.75, 2.5), "medium", "Single Human", "Not Engaging", 1
        )
        self.paths = {path.name: path for path in default_paths()}

    def test_social_context_changes_decision_for_fixed_geometry(self) -> None:
        independent = Scene(
            "independent", "Independent", "Low", "", "",
            (self.left, self.right),
        )
        conversation = Scene(
            "conversation", "Conversation", "Low", "", "",
            (
                Agent("Agent1", self.left.position, "medium", "Single Human", "Conversing", 1),
                Agent("Agent2", self.right.position, "medium", "Single Human", "Conversing", 1),
            ),
        )
        independent_rules = infer_requirements(independent)
        conversation_rules = infer_requirements(conversation)
        self.assertTrue(
            assess_path(independent, self.paths["straight"], independent_rules, "proposed").accepted
        )
        self.assertFalse(
            assess_path(conversation, self.paths["straight"], conversation_rules, "proposed").accepted
        )
        self.assertTrue(
            assess_path(conversation, self.paths["bypass_left"], conversation_rules, "proposed").accepted
        )

    def test_relative_annotations_ground_symbolic_routes_without_metric_geometry(self) -> None:
        annotation = {
            "Interaction_Type": "With Traffic",
            "Context": {"Crowd Density": "Low"},
            "Agents": {
                "Agent1": {
                    "PositionToRobot": {
                        "Cardinal": "North",
                        "EgocentricSpatialTerms": "In Front",
                        "ClockPositions": "12 O'Clock",
                        "Degree": "0 Degrees",
                    },
                    "ProximityToRobot": {
                        "QualitativeDescriptors": "Medium",
                        "DistanceRanges": "1.5-3",
                    },
                    "Type": "Single Human",
                    "Interaction Orientation": {"Engagement Type": "Not Engaging"},
                },
                "NumberOfAgents": "1",
            },
        }
        scene = parse_scene(json.dumps(annotation), 0)
        paths = default_paths(relative=True)
        requirements = infer_requirements(scene, active_interaction=False)
        assessments = {
            path.name: assess_path(scene, path, requirements, "proposed")
            for path in paths
        }
        self.assertTrue(assessments["straight"].relative_conflict)
        self.assertTrue(assessments["bypass_left"].accepted)
        self.assertIsNone(scene.agents[0].position)
        self.assertTrue(requirements[0].relative_cells)
        self.assertIsNone(requirements[0].center)

    def test_requirement_library_records_rule_provenance_and_profile_expansion(self) -> None:
        annotation = {
            "Agents": {
                "Agent1": {
                    "PositionToRobot": {
                        "Cardinal": "North West",
                        "EgocentricSpatialTerms": "In Front Left",
                        "ClockPositions": "10 O'Clock",
                    },
                    "ProximityToRobot": {
                        "QualitativeDescriptors": "Medium",
                        "DistanceRanges": "1.5-3",
                    },
                },
                "NumberOfAgents": "1",
            }
        }
        scene = parse_scene(json.dumps(annotation), 2)
        default = infer_requirements(scene, active_interaction=False)
        personalized = infer_requirements(
            scene,
            active_interaction=False,
            profile=NavigationProfile(personal_space_buffer_bands=2),
        )
        self.assertEqual(len(default[0].relative_cells), 1)
        self.assertEqual(len(personalized[0].relative_cells), 3)
        evidence = default[0].grounding_evidence[0]
        self.assertEqual(evidence["rule_id"], "personal-space")
        self.assertIn("rule_version", evidence)
        self.assertEqual(
            evidence["participants"][0]["position"]["distance_range"], "1.5-3"
        )

    def test_custom_requirement_library_changes_grounding_and_reports_version(self) -> None:
        annotation = {
            "Agents": {
                "Agent1": {
                    "PositionToRobot": {
                        "Cardinal": "North",
                        "EgocentricSpatialTerms": "In Front",
                    },
                    "ProximityToRobot": {
                        "QualitativeDescriptors": "Medium",
                        "DistanceRanges": "1.5-3",
                    },
                },
                "NumberOfAgents": "1",
            }
        }
        scene = parse_scene(json.dumps(annotation), 5)
        default = infer_requirements(scene, active_interaction=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rules.json"
            library = json.loads(
                (Path(__file__).resolve().parents[1] / "configs" / "social_requirements.json")
                .read_text(encoding="utf-8")
            )
            library["library_id"] = "custom-test-library"
            library["library_version"] = "9.0.0"
            library["rules"][0]["base_angular_buffer_steps"] = 1
            path.write_text(json.dumps(library), encoding="utf-8")
            custom = infer_requirements(
                scene, active_interaction=False, library_path=path
            )
        self.assertEqual(len(default[0].relative_cells), 1)
        self.assertEqual(len(custom[0].relative_cells), 3)
        self.assertEqual(
            custom[0].grounding_evidence[0]["library_id"], "custom-test-library"
        )
        self.assertEqual(
            custom[0].grounding_evidence[0]["library_version"], "9.0.0"
        )

    def test_vlm_interaction_candidates_use_only_known_near_medium_ranges(self) -> None:
        agents = {}
        for index, (cardinal, sector, distance_range) in enumerate(
            (
                ("North West", "In Front Left", "0.5-1.5"),
                ("North East", "In Front Right", "1.5-3"),
                ("South", "Behind", ">3"),
            ),
            start=1,
        ):
            agents[f"Agent{index}"] = {
                "PositionToRobot": {
                    "Cardinal": cardinal,
                    "EgocentricSpatialTerms": sector,
                },
                "ProximityToRobot": {
                    "QualitativeDescriptors": "Far" if distance_range == ">3" else "Medium",
                    "DistanceRanges": distance_range,
                },
            }
        scene = parse_scene(json.dumps({"Agents": agents}), 8)
        interaction_rules = [
            item
            for item in infer_requirements(scene, active_interaction=True, interactions=[
                {"type": "conversation", "participants": ["Agent1", "Agent2"], "uncertain": False}])
            if item.kind == "interaction_space"
        ]
        self.assertEqual(len(interaction_rules), 1)
        self.assertEqual(
            set(interaction_rules[0].participant_ids), {"Agent1", "Agent2"}
        )
        trace = describe_relative_grounding(scene, active_interaction=True)
        far_agent = next(item for item in trace["agents"] if item["agent_id"] == "Agent3")
        self.assertFalse(far_agent["selected_for_interaction_grounding"])
        self.assertIn("association", far_agent["selection_reason"])

    def test_feedback_updates_contextual_route_preference_for_later_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotation = {
                "Interaction_Type": "With Traffic",
                "Context": {"Crowd Density": "Low"},
                "Robot": {"Action Intention": "Move Straight"},
                "Agents": {"NumberOfAgents": "0"},
            }
            prediction_path = root / "prediction.jsonl"
            prediction_path.write_text(
                json.dumps({
                    "dataset": {"id": "amir-pyh/SNEI", "row_index": 4},
                    "sample_id": "sample-4",
                    "ground_truth": annotation,
                    "prediction": {
                        "route_choice": "straight",
                        "method": "risk_aware_vlm",
                    },
                    "grounding": {"requirements": []},
                }) + "\n",
                encoding="utf-8",
            )
            profile_path = root / "profile.json"
            profile_path.write_text(
                json.dumps({"profile_name": "test-user", "preferred_routes": {}}),
                encoding="utf-8",
            )
            feedback_log = root / "feedback.jsonl"
            result = record_route_feedback(
                prediction_path,
                4,
                "bypass_right",
                profile_path,
                feedback_log,
            )
            self.assertEqual(result["feedback"]["previous_route"], "straight")
            profile = load_navigation_profile(profile_path)
            scene = parse_scene(json.dumps(annotation), 4)
            choice = choose_risk_aware_path(
                scene,
                default_paths(relative=True),
                infer_requirements(scene, active_interaction=False, profile=profile),
                profile=profile,
            )
            self.assertEqual(choice, "bypass_right")
            logged = json.loads(feedback_log.read_text(encoding="utf-8"))
            self.assertEqual(logged["preferred_route"], "bypass_right")
            self.assertIsNone(logged["previous_context_preference"])
            self.assertEqual(
                logged["profile_after"]["preferred_routes"]["with traffic|low"],
                "bypass_right",
            )
            self.assertIn("does not train the VLM", logged["future_application"])

    def test_photography_view_region_rejects_background_path(self) -> None:
        scene = Scene(
            "photo",
            "Photography",
            "Low",
            "A photographer takes a picture of the subject.",
            "",
            (
                Agent(
                    "Agent1", Point(-1.0, 2.0), "medium", "Photographer",
                    "Photographing", 1, "photographer",
                ),
                Agent(
                    "Agent2", Point(0.0, 2.0), "medium", "Subject",
                    "Being photographed", 1, "subject",
                ),
            ),
        )
        requirements = infer_requirements(scene)
        self.assertIn("viewing_region", {item.kind for item in requirements})
        self.assertFalse(
            assess_path(
                scene, make_path("through_view", 1.5), requirements, "proposed"
            ).accepted
        )
        self.assertTrue(
            assess_path(
                scene, make_path("outside_view", -2.5), requirements, "proposed"
            ).accepted
        )

    def test_planner_returns_the_exact_selected_candidate(self) -> None:
        scene = Scene(
            "conversation",
            "Conversation",
            "Low",
            "",
            "",
            (
                Agent("Agent1", self.left.position, "medium", "Single Human", "Conversing", 1),
                Agent("Agent2", self.right.position, "medium", "Single Human", "Conversing", 1),
            ),
        )
        requirements = infer_requirements(scene)
        assessments = tuple(
            assess_path(scene, path, requirements, "proposed")
            for path in default_paths()
        )
        self.assertEqual(choose_path(assessments), "bypass_left")

    def test_risk_aware_planner_moves_when_only_social_costs_are_violated(self) -> None:
        scene = Scene("open", "", "Low", "", "", ())
        moderate_social_zone = (
            Requirement(
                "personal:test",
                "personal_space",
                (),
                center=Point(0.0, 3.0),
                radius=3.0,
            ),
        )
        self.assertEqual(
            choose_path(
                tuple(
                    assess_path(scene, path, moderate_social_zone, "proposed")
                    for path in self.paths.values()
                )
            ),
            "wait",
        )
        self.assertEqual(
            choose_risk_aware_path(
                scene, tuple(self.paths.values()), moderate_social_zone
            ),
            "wait",
        )
        severe_social_zone = (
            Requirement(
                "personal:test",
                "personal_space",
                (),
                center=Point(0.0, 3.0),
                radius=20.0,
            ),
        )
        self.assertEqual(
            choose_risk_aware_path(
                scene, tuple(self.paths.values()), severe_social_zone
            ),
            "wait",
        )

    def test_controlled_benchmark_matches_assertions(self) -> None:
        result = run_controlled_benchmark()
        self.assertAlmostEqual(result["geometry_vs_expected"]["accuracy"], 2 / 3)
        self.assertEqual(result["proposed_vs_expected"]["accuracy"], 1.0)

    def test_vlm_group_gate_uses_annotated_participants_only(self) -> None:
        scene = Scene(
            "model-predicted-group",
            "With Traffic",
            "Low",
            "",
            "",
            (
                Agent("Agent1", self.left.position, "medium", "Single Human", "Not Engaging", 1),
                Agent("Agent2", self.right.position, "medium", "Single Human", "Not Engaging", 1),
            ),
        )
        rules = infer_requirements(scene, active_interaction=True, interactions=[
            {"type": "conversation", "participants": ["Agent1", "Agent2"], "uncertain": False}])
        interaction_rules = [
            rule for rule in rules if rule.kind == "interaction_space"
        ]
        self.assertEqual(len(interaction_rules), 1)
        self.assertEqual(
            set(interaction_rules[0].participant_ids), {"Agent1", "Agent2"}
        )
        predicted_group_ids = [
            rule.participant_ids for rule in interaction_rules
        ]
        engaged_scene = Scene(
            "model-predicted-group",
            "With Traffic",
            "Low",
            "",
            "",
            (
                Agent("Agent1", self.left.position, "medium", "Single Human", "Conversing", 1),
                Agent("Agent2", self.right.position, "medium", "Single Human", "Conversing", 1),
                Agent("Agent3", Point(0.0, 6.0), "far", "Single Human", "Not Engaging", 1),
            ),
        )
        rules = infer_requirements(engaged_scene, active_interaction=True, interactions=[
            {"type": "conversation", "participants": ["Agent1", "Agent2"], "uncertain": False}])
        interaction_rules = [
            rule for rule in rules if rule.kind == "interaction_space"
        ]
        self.assertEqual(
            [rule.participant_ids for rule in interaction_rules],
            predicted_group_ids,
        )
        self.assertNotIn(
            "interaction_space",
            {rule.kind for rule in infer_requirements(scene, active_interaction=False)},
        )

    def test_vlm_labels_are_validated(self) -> None:
        result = parse_prediction("Yes.", "Bypass to the left.")
        self.assertTrue(result["active_group"])
        self.assertEqual(result["direct_path_choice"], "bypass_left")
        with self.assertRaises(ModelOutputError):
            parse_prediction("not sure", "maybe left or right")

    def test_snei_action_basic_maps_to_coarse_action_labels(self) -> None:
        self.assertEqual(canonical_action_basic("Move Forward"), "straight")
        self.assertEqual(canonical_action_basic("Stop"), "wait")
        self.assertEqual(canonical_action_basic("Turn Left"), "bypass")
        self.assertIsNone(canonical_action_basic("Unknown"))

    def test_method_prediction_preserves_snei_ground_truth_schema(self) -> None:
        scene = Scene(
            "sample-1", "", "Low", "", "Move Straight", (), metadata={"row_index": 0}
        )
        ground_truth = {
            "Robot": {
                "Action Intention": "Move Straight",
                "Action": {"Basic": "Move Forward", "Cardinal": "North"},
            },
            "Agents": {"NumberOfAgents": "0"},
        }
        prediction = {
            "active_group": False,
            "scene_interaction": "independent_people",
            "direct_path_choice": "straight",
            "active_group_response": "No.",
            "direct_path_response": "straight",
        }
        result = _evaluate_vlm_scene(
            scene,
            prediction,
            ground_truth,
            "image-hash",
            NavigationProfile(),
            "batch2",
        )
        _mark_evaluation_examples([result])
        record = _method_prediction_record(result, "geometry", NavigationProfile())
        self.assertEqual(record["ground_truth"], ground_truth)
        self.assertEqual(record["dataset"]["split"], "train")
        self.assertEqual(record["evaluation"]["raw_snei_action_basic"], "Move Forward")
        self.assertEqual(
            record["evaluation"]["coarse_action_basic_reference_class"], "straight"
        )
        self.assertEqual(
            record["prediction"]["Robot"]["Action Intention"], "Move Straight"
        )
        self.assertNotIn("vision_model", record["prediction"])
        self.assertEqual(
            record["grounding"]["input_sources"],
            [
                "SNEI ground_truth.Agents relative position sectors and distance bands",
                "SNEI ground_truth.Obstacles relative position sectors and distance bands",
            ],
        )

    def test_duplicate_image_rows_do_not_get_double_counted(self) -> None:
        duplicate_a = {
            "image_sha256": "same",
            "source_ground_truth": {"Robot": {"Action Intention": "Move Straight"}},
            "scene": Scene("a", "", "", "", "", (), metadata={"row_index": 0}),
            "evaluation_included": True,
        }
        duplicate_b = {
            "image_sha256": "same",
            "source_ground_truth": {"Robot": {"Action Intention": "Move Straight"}},
            "scene": Scene("b", "", "", "", "", (), metadata={"row_index": 1}),
            "evaluation_included": True,
        }
        conflict = {
            "image_sha256": "conflict",
            "source_ground_truth": {"Robot": {"Action Intention": "Bypass"}},
            "scene": Scene("c", "", "", "", "", (), metadata={"row_index": 2}),
            "evaluation_included": True,
        }
        conflict_copy = {
            "image_sha256": "conflict",
            "source_ground_truth": {"Robot": {"Action Intention": "Wait For Clear Path"}},
            "scene": Scene("d", "", "", "", "", (), metadata={"row_index": 3}),
            "evaluation_included": True,
        }
        summary = _mark_evaluation_examples(
            [duplicate_a, duplicate_b, conflict, conflict_copy]
        )
        self.assertTrue(duplicate_a["evaluation_included"])
        self.assertFalse(duplicate_b["evaluation_included"])
        self.assertFalse(conflict["evaluation_included"])
        self.assertFalse(conflict_copy["evaluation_included"])
        self.assertEqual(summary["exact_duplicate_rows_excluded"], 1)
        self.assertEqual(summary["conflicting_image_groups_excluded"], 1)


if __name__ == "__main__":
    unittest.main()
