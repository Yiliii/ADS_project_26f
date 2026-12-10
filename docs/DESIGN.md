# Design and research rationale

## Intended contribution

The useful contribution is an inspectable bridge from social context to a set of eligible navigation alternatives, followed by preference based selection. A scene can admit several reasonable routes. Agreement with one recorded action is therefore insufficient to establish quality. Customization is useful when it resolves a choice among alternatives, or deliberately changes a bounded comfort margin while preserving the configured hard requirements.

Three hypotheses organize the experiments.

1. Explicit social requirements change the candidate set in context dependent ways beyond occupancy alone.
2. Preferences change the selected candidate when several candidates remain eligible, without overriding hard exclusions.
3. Intermediate records make failures attributable to context recognition, association, grounding, checking or interpretation.

These are hypotheses. Passing authored tests establishes implementation behavior, not social validity or empirical superiority.

## Processing contract

The dataset adapter produces observations. A model predicts context and associates participants with available entity IDs. The requirement library activates implemented grounding handlers. A checker evaluates the same candidates for every ablation. The selector ranks eligible alternatives using effort, social cost and preferences. The trace preserves the observations, constraints, scores and decision reason.

Reference annotations are loaded only by the evaluator. SNEI descriptions, robot actions and engagement labels never enter the new VLM context prompt. The model receives the image and an auxiliary roster of annotation IDs, person counts and qualitative positions. Participant predictions are consequently annotation assisted, not image only detections. The roster can be incomplete or incorrect. Identity accuracy still needs independent assessment.

## Participant associations

A positive interaction existence prediction does not establish which people interact. The previous all pairs construction has been removed from qualitative grounding. An explicit interaction lists participant IDs and uncertainty. IDs must exist in the observation roster and cannot repeat. Duplicate groups collapse to one group. Uncertain groups do not create hard relationships.

The annotation proxy mode can use one annotated entity representing several engaged people. It does not pair separately annotated individuals solely because each is engaged. In the original controlled metric examples, exactly two engaged individuals provide an authored proxy relationship. Model based metric grounding requires explicit associations. These sources must be reported separately.

The model emits interaction type, visible person count, explicit groups, a factual caption and a concise public explanation. Null and unresolved outputs are meaningful. Invalid outputs are recorded in the inference manifest and cannot silently become negative predictions in the primary study.

A structured association is a prediction rather than proof of a relationship. No confidence number is treated as a calibrated probability. The current uncertainty policy suppresses unresolved group constraints and reports the resulting coverage gap. It can miss social restrictions. It is not a conservative safety guarantee. A later application may choose to stop or request review when this happens.

## Spatial abstraction

SNEI positions remain categorical. No metric coordinates are reconstructed from language. The default symbolic candidates occupy these frontal lanes at every near, medium and far band.

| Candidate | Occupied sector at each band | Effort |
| :--- | :--- | :--- |
| straight | front | 1.00 |
| bypass_left | front_left | 1.25 |
| bypass_right | front_right | 1.25 |

Side and rear sectors do not overlap these forward alternatives. The abstraction models alternative corridors, not an executable lane change from a shared start. Actual robot body width, initial turning motion, obstacles outside the roster and free ground cannot be established. A near center observation blocks the center corridor. A near left observation blocks the left corridor. The previous assumption that every route shares the near center cell has been removed.

Qualitative personal space uses expanded participant cells. Interaction space uses a union of expanded associated participant cells. It is an explicit categorical proxy, not a measured polygon between people. The default interaction angular expansion is one adjacent sector on either side. The primary study grounds hard rules at level zero. A nonzero comfort level adds angular steps and expands distance bands. The additional cells are soft comfort regions. Angular expansion is necessary because all depth bands in a lane are already traversed. Clipping and saturation can make some comfort levels behaviorally identical. The legacy grounding entry point retains its range-band expansion policy.

Metric scenarios supply actual points in a declared common frame. Default synthetic paths are polylines from the origin to a goal six units forward. Physical clearance is 0.35. Personal space starts at 0.65 m. The study uses the optional 0.15 m per profile level as a comfort expansion. Dense scenes use at least 0.8. Conversation relationships use segment capsules with radius 0.65 plus the interaction increment. Group entities use the authored circular approximation. Photography additionally uses role identified line protection and a viewing region extending four units behind the subject relative to the photographer to subject direction, with a 40 degree half angle.

These metric constants are authored defaults in the implemented handlers. They are not learned social norms and are not established universal values. Geometry is supplied by the scenario author, not recovered from SNEI. Viewing region checks intersect every path segment with the cone triangle, so sparse path points cannot jump over the region. Boundary contact is rejected. Photography geometry is available only with supported metric roles and positions. A SNEI photography label does not establish a viewing cone.

## Requirements and preferences

The library records stable rule identity, version, kind, trigger, allowed evidence, severity and uncertainty. Grounding semantics are implemented by a small set of Python handlers. Changing a trigger string does not create a new algorithm. Unsupported rule kinds fail validation. This is intentionally a finite library, not an arbitrary natural language rule executor.

The default library marks personal space, interaction space and viewing region requirements as hard. Severity can be customized in a separate library for an explicitly named policy condition. The generic physical or symbolic occupancy checks remain hard even in the soft social ablation. The strict selector assesses only hard requirements for eligibility and retains social measurements for its trace.

Preference changes cannot change rule severity or physical clearance. The bounded profile supports one route preference and one personal or interaction buffer adjustment per instruction. Buffer levels range from zero to two. The fixed core uses zero optional buffer. Requested increases and decreases affect only the soft comfort envelope in the primary study. Conditional and negated route instructions are rejected because the current schema cannot faithfully represent them. Conflicts, unsupported requests and boundary failures are recorded. They are not silently converted into supported positive requests.

The model interpreter and deterministic parser feed the same bounded profile update. VLM interpretation is not presumed better. The instruction comparison evaluates extracted fields as well as the resulting profiles and selected routes.

## Selection and costs

The proposed selector rejects hard conflicts, then minimizes route effort plus social intrusion cost plus preference penalties over eligible candidates. Model route preference is disabled in the primary ablations to isolate explicit requirements and user preferences. A mismatch adds the profile weight when the requested moving route is itself eligible. Waiting occurs when no moving route is eligible, the minimum score reaches the configured wait cost, or the user explicitly prefers waiting in the current context.

A preference can be outweighed by effort. This is intentional soft ranking. To make a preference more influential, change its weight and report that configuration. It remains unable to make a hard rejected route eligible.

The default relative effort values and all costs are utility units. Metric route effort is polyline length, while social penetration and preference penalties are authored utility terms. Their weights require sensitivity analysis. The legacy trace names containing `m_equivalent` should not be interpreted as observed physical measurements.

Overlapping qualitative social cells are charged once across requirements. Every original requirement remains in the evidence trace, preserving attribution without multiplying cost because of duplicate coverage. Metric social costs remain sums of capsule penetrations. This measures combined norms rather than geometric union area. The distinction must be stated when comparing metric scenarios.

## Controlled ablations

| Method | Shared occupancy | Personal space | Interaction rules | User interpretation | Social enforcement |
| :--- | :--- | :--- | :--- | :--- | :--- |
| geometry | Yes | No | No | No | None |
| personal | Yes | Yes | No | No | Hard library rules |
| strict | Yes | Yes | Yes | No | Hard library rules |
| strict_personalized | Yes | Yes | Yes | Yes | Hard library rules |
| soft_personalized | Yes | Yes | Yes | Yes | Soft social cost only |

All variants receive the same observations, context and candidate paths. Neutral methods clear route preferences. Buffer values in the supplied base profile remain fixed across neutral methods. Instruction changes apply only to personalized methods. The last two methods isolate enforcement policy. The first two isolate personal space. In the supplied SNEI configuration, the personal core covers the same cells as occupancy, so these methods coincide. Metric scenes can distinguish them. The second and third isolate relationship requirements.

The historical direct VLM baseline sees a different input problem and is not a controlled component ablation. It remains in the compatibility runner for descriptive comparison only.

## Defensible conclusions and limits

The implementation can demonstrate reproducible candidate checks, traceability, bounded preference changes and controlled behavior differences. Human route judgments are necessary to evaluate social appropriateness. Independent requirement labels are necessary to evaluate inference correctness. A dataset of static images cannot establish temporal properties or closed loop navigation performance.

Do not describe authored examples as human ground truth, internal rule consistency as independent social approval, annotation assisted associations as visual detections, or symbolic effort as measured path efficiency. The method does not currently support arbitrary preferences, continuous control or learned calibration.
