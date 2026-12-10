# Dataset, model and output contracts

## Portable scenes

Each JSONL line is an object with `schema` equal to `ads-study/2`, a unique `sample_id`, a `scene` object, a validated `context`, a declared `context_source` and an optional instruction. The scene's sample ID must match the outer ID. Use `examples/scenes.jsonl` as executable examples. `scene_from_dict` validates and converts these records to the core dataclasses.

| Scene field | Meaning |
| :--- | :--- |
| sample_id | Stable identity, preferably image content hash for image datasets |
| interaction_type | Context label for authored scenes, replaced by predicted context in the primary study |
| crowd_density | Observation or externally supplied categorical density |
| perception | Optional input description, cleared for exported SNEI to avoid label leakage |
| robot_intention | Optional legacy field, cleared for exported SNEI and unused by the study planner |
| agents | Entity records with stable IDs, person count, optional role and one supported position representation |
| obstacles | Actual metric points only |
| relative_obstacles | Qualitative positions only |
| metadata | Source, coordinate representation, audit information and explicit associated interactions |

Each agent records `agent_id`, `position`, `proximity`, `kind`, `engagement`, `people_count`, `role` and `relative_position`. The last two have defaults in Python but should be explicit in interchange files. Position is null or an object with x and y in the common metric frame. Qualitative relative positions contain bearing sector, cardinal text, egocentric text, clock text, degree label, selected bearing source, conflict flag, original distance range and descriptor, band and source fields. See `types.py` and the examples for exact names.

The qualitative representation is selected by `scene.metadata.spatial_representation` equal to `qualitative_relative`. It cannot silently mix metric agent coordinates. Allowed bands are near, medium, far and unknown. The eight bearing sectors are front, front_right, right, rear_right, rear, rear_left, left and front_left. A new adapter must define how its source frame maps into these sectors. Global north is not universally robot forward.

Metric observations must share the robot frame and units used by the candidate paths. The default metric examples use x to the robot's right, y forward and the origin at the robot. The toolkit does not estimate transforms or camera calibration. Provide custom polylines when the actual goal differs from the default six unit forward goal.

Optional `candidates` contains name, points, length and relative_lane for each moving alternative. Current public route names are straight, bypass_left and bypass_right. Wait is handled as a decision outcome. Metric candidates need at least two points and a positive finite effort. Qualitative candidates need center, left or right lane. A different action vocabulary requires updating route schema, instruction vocabulary and evaluation labels together. JSON interchange supports another dataset without promising arbitrary action semantics.

## Context predictions

The required context fields are:

```json
{
  "active_group": true,
  "interaction_type": "conversation",
  "people_count": 3,
  "interactions": [
    {
      "type": "conversation",
      "participants": ["Agent1", "Agent2"],
      "uncertain": false
    }
  ],
  "caption": "Two people are conversing while a third person stands nearby.",
  "explanation": "The conversation supports preserving the associated interaction space."
}
```

`active_group` can be null. `people_count` can be null. Allowed scene types are conversation, photography, group_activity, independent_people and unknown. Group types are conversation, photography and group_activity. Unresolved groups use empty participants and uncertain true. IDs must be known and unique. An inactive scene cannot contain group records. The current implementation does not calibrate model uncertainty.

Additional context provenance keys allowed by the workflow are raw_response, prompt_version and association_source. Arbitrary generated keys do not silently become planner instructions. The declared source distinguishes unresolved input, authored fixture, VLM annotation assisted observations and any explicitly prepared oracle condition. Human reference labels should never be used to build the ordinary predicted condition. An oracle experiment must be named as such and evaluated separately.

Photographer and subject roles belong to the observation entities for metric viewing regions. The generic qualitative interaction requirement does not infer a photographic cone or a metric line from sector labels.

## Backend interface

A backend is a Python module with a callable factory, typically a class. Its constructor accepts `model_path` and `offline`. Use `--backend package.module:Factory`. This is an explicit local Python extension point, not a guarantee that every Transformers checkpoint uses the same model class.

The methods are:

```python
predict_context(image_bytes, roster) -> dict
interpret_personalization(image_bytes, instruction, context, profile) -> dict
answer_questions(image_bytes, questions, roster) -> dict
```

Only implement the latter two if the selected workflow uses them. Structured outputs are validated by the same core parsers for every backend. Recommended provenance attributes are model_source, model_id and revision. Preserve raw output and backend versions when implementing your adapter.

The default backend uses local Qwen2 VL weights with deterministic generation. It does not download weights when given a local path. The `vision` extra supplies Transformers dependencies. Install the appropriate PyTorch build for your machine separately. Another model can produce the same context JSON without changing requirement grounding, ranking or evaluation.

A model's inability to match visual people to annotation IDs should appear as uncertain association. Do not emit arbitrary IDs simply to meet the schema. For a stronger image based pipeline, provide a detector or tracker with stable entity identities and bounding boxes, and implement the corresponding visual matching adapter. This revision does not invent bounding boxes for SNEI.

## Instructions and profiles

The supported interpretation has preferred_route, space_target, space_delta and rationale. Route is a known route or null. Target is personal, interaction or null. Delta is an integer of minus one, zero or one. Null target and zero delta must appear together. A completely unsupported request raises an interpretation error. The current schema cannot express arbitrary conditional or multiple ranked preferences.

The deterministic interpreter directly returns updated profile fields. The VLM interpretation is first validated, then converted using the same bounded profile semantics. The matched comparison uses the balanced base profile for both. A persistent application can use `profile.py` and the original feedback and personalization interfaces to save updates with an append only trace. The primary study intentionally starts each row from an independent profile.

## Independent labels

Each label row identifies a sample, an annotator and human provenance. Acceptable routes are a mapping from route names to true, false or null. A missing value is unknown. Groups, requirements, optional question answers and reference text remain separate from model inputs.

The evaluator permits partial label coverage and reports support. It rejects duplicate sample and annotator pairs and labels for unknown decision samples. A completed explanation review file can be supplied separately. Its method specific judgments must identify the corresponding sample and reviewer.

## Outputs and reproducibility

`decisions.jsonl` has one row per sample and method. It includes eligible alternatives, scores, hard conflict evidence, grounded requirements, selected rule flags, context provenance, interpretation, instruction error, spatial coverage, actual profile, public trace explanation, latency and wait reason. These records expose why a preferred route was excluded and whether several alternatives remained.

`manifest.json` contains the input digest, library content and digest, profile, method list, interpreter, route abstraction identifier, Python version and source module hashes. Inference has a separate manifest and cache with the prompt, model identity, image hashes and generation settings. Keep these files together when sharing an experiment.

The model cache fingerprints local JSON config content and weight file sizes and timestamps. It does not hash all model tensor bytes. Pin an immutable snapshot and preserve the model manifest for reproducibility. Numeric determinism across hardware and library versions is not guaranteed by greedy decoding alone.

The reference evaluator produces structured JSON with per metric support, set counts, language status, agreement and provenance digests. It does not fill unavailable metrics with fabricated values. Use the JSON output to build your final report after real evaluation.

## Adding a rule or representation

A new rule needs a stable identity, an applicability definition, supported evidence, participant semantics, grounding handler, severity, violation predicate and independent tests. Add its kind to library validation only after implementing the handler. Add positive, negative, boundary, uncertain and unrelated bystander cases. Do not describe editing a JSON trigger as adding a new reasoning ability.

A new spatial representation needs a candidate generator and assessment functions with explicit units. Keep qualitative and metric results separate. A future temporal extension needs time indexed observations and requirements, a waiting dynamics model and temporal reference judgments. The existing static checker is not a temporal verifier.

## Final study behavior

Declare one representation per record. For qualitative records use the explicit qualitative_relative tag and keep positions and obstacles qualitative. Metric coordinates and candidate vertices must be finite, and metric candidates use no symbolic lane. Supply custom path effort in the declared units (meters for metric paths). Missing candidates are not treated as rejected during reference scoring. The final study records effort by unit to avoid pooling symbolic and metric quantities. The fixed core remains unchanged when user preferences adjust optional comfort.
