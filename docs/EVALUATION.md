# Evaluation and annotation protocol

## What is borrowed from OpenDriveVLA

The adaptation follows separate evaluation of scene understanding, question answering and language generation. The primary paper is [OpenDriveVLA](https://arxiv.org/abs/2503.23463). The supplied arXiv v2 paper uses Table II for nu-Caption and nuScenes-QA and Table III for Nu-X language metrics.

| Source task or metric | Project adaptation | Reference needed |
| :--- | :--- | :--- |
| Existence | Interaction existence accuracy, with unknown predictions scored as unsuccessful on known targets | Human visible interaction judgments |
| Counting | Exact visible person count accuracy and MAE on answered counts | Human visible person counts |
| Object | Participant set precision, recall and F1, plus exact typed group set F1 | Independently associated roster entities |
| Status | Interaction type accuracy | Human activity labels |
| Comparison | Exact answer accuracy for explicitly supplied comparison questions | A defined question and an independently judged answer |
| BLEU | Unsmoothed corpus BLEU-1, BLEU-2, BLEU-3 and BLEU-4 using whitespace tokens | Reference captions or explanations |
| METEOR | Best reference METEOR per prediction, averaged | Reference text and NLTK lexical resources |
| ROUGE L | Best reference F1 per prediction, with stemming, averaged | Reference text |
| BERTScore | Best reference F1 using a local encoder and all configured encoder layers | Reference text and local text encoder |

CIDEr is not implemented in this revision. With small and often single reference social explanations, a corpus consensus score is not the first evaluation priority. No output is named CIDEr or presented as reproducing the paper's benchmark. The implemented language scores use their documented preprocessing and should not be compared numerically with OpenDriveVLA's results.

## Primary navigation evaluation

The main target is an acceptable set, not a single canonical route. For each selected image and declared goal, label each offered option (straight, bypass left, bypass right or wait) independently as acceptable, unacceptable or unknown. Several routes can be acceptable.

The annotation should judge social acceptability at the declared abstraction level. Annotators must not invent physical free space, camera calibration or future motion. If the image cannot support a judgment, use unknown. A separate metric trajectory dataset can supply collision and clearance truth. SNEI images alone do not supply it.

| Output metric | Definition | Denominator |
| :--- | :--- | :--- |
| selected_acceptability | Whether the selected route belongs to the human acceptable set | Scenes with a known judgment for the selected route |
| rejection precision | Fraction of model rejected moving candidates judged unacceptable | Rejected candidates with known labels |
| rejection recall | Fraction of unacceptable moving candidates rejected | Unacceptable candidates with known labels |
| unnecessary_wait_rate_given_wait | A wait despite at least one known acceptable moving alternative | Wait scenes with a known acceptable moving alternative or complete moving labels |
| preference_satisfaction_given_acceptable_preference | Selection of the requested route when a human judge marks it acceptable | Scenes with a supported interpreted route preference and a known acceptable judgment for it |
| extra_route_effort_vs_known_acceptable_minimum | Selected route effort minus minimum effort of known acceptable moving alternatives | Known acceptable moving selections with an acceptable alternative |
| multiple_eligible_scenes | Count of scenes preserving more than one eligible moving alternative | All processed scenes |
| internal_selected_rule_flags | Selections violating the same grounded library used internally | Diagnostic only |

Rejection F1 measures a checker using independent acceptability labels. The study keeps core eligibility invariant under both route and comfort preferences. Changes to optional comfort can alter the ranking and the threshold decision. The soft ablation can admit social violations by design.

Extra effort has separate output keys ending in symbolic, meters, or unspecified for old traces. Default metric route effort uses polyline length. Custom metric candidates must supply effort in meters. Evaluate each representation separately. Waiting has no path length and is excluded from that effort comparison.

A desired preference may still conflict with a predicted hard rule despite being judged socially acceptable. The preference metric intentionally reveals such missed opportunities. It is not a claim that every user request must be followed.

## Context and requirements

The template uses these conventions.

1. `interaction_exists` is true, false or null.
2. `people_count` counts visible people, not annotation entities. It is null if sufficiently precise counting is not possible.
3. `interaction_type` uses conversation, photography, group_activity or independent_people. Use null for an unjudgeable or unsupported activity.
4. `groups` is a list of typed participant groups using roster IDs. Use null if association is unknown. Use an empty list only after judging that no applicable group exists.
5. `requirements` is a list of objects with `kind` and `participant_ids`. Supported kinds are personal_space, interaction_space and viewing_region. Use null for unknown and an empty list for an assessed empty set.
6. `caption_references` and `explanation_references` contain independently written text. Do not copy model outputs as references.

A roster entity can represent multiple people. Participant F1 compares entity IDs. Group F1 compares interaction type together with the exact unordered participant set. Two separate conversations cannot be replaced by one merged group without penalty. Requirement F1 compares kind and participant set. It does not measure boundary geometry or severity correctness. Those need additional labels and a compatible spatial representation.

Report personal and interaction requirements separately in error analysis. A high aggregate score dominated by routine personal space instances does not establish useful relationship inference.

Open ended distance ranges spanning several bands remain unknown. Conflicting bearing fields preserve the selected source and conflict flag. The adapter retains the original bearing precedence rather than treating disagreements as resolved truth. Report results stratified by these flags, or create an independent corrected observation set. Do not silently tune the precedence to improve final scores.

## Annotation procedure

Select a diverse subset before inspecting planner outputs. Include no interaction, two interacting people, several nearby unrelated people, multiple groups, group entity annotations, crowded scenes and uncertain or occluded relationships. Include photography only when the scene supports meaningful judgments. SNEI may not contain enough examples of every motivating scenario.

Use at least two independent reviewers where feasible. Ask reviewers to apply the same written policy and abstraction. Preserve disagreements and allow unknown labels. Review a pilot subset to resolve instructions, then freeze the rubric before final labels are collected. Any later adjudication should be retained separately from the original judgments.

The browser annotation form hides model outputs. It shows the input image and auxiliary roster. It is intended for route, group and requirement judgments. It does not prove annotation independence, and a participant who authored the rules should not be represented as an unrelated external reviewer.

The evaluator averages available reviewer judgments within each scene before averaging scenes. Set metric counts are averaged over reviewers within the scene and then summed. With multiple reviewers these counts can be fractional. Undefined precision, recall or F1 remains null rather than becoming a perfect score. Sample support is shown for each ordinary metric.

Pairwise route agreement is measured only where both reviewers supplied known judgments. The reported pooled pairwise kappa is a descriptive aggregation across reviewer pairs and route items. It is not a substitute for a full reliability analysis or a fixed two reviewer Cohen kappa design. Kappa remains null when chance agreement makes it undefined. Confidence intervals are not implemented. For statistical claims, bootstrap by source image, preserving all repeated instructions and judgments belonging to that image.

## Explanation evaluation is a second phase

The factual context explanation is generated before planning. It should not be described as a post hoc explanation of the selected route. The separate `trace_explanation` is assembled from the actual selection reason and eligible alternatives.

Review explanation outputs only after independent route labels are collected. A method specific review is essential because methods can choose different routes.

```bash
python -m ads_nav.study review-kit --decisions results/final_study/snei/decisions.jsonl --output data/explanation_reviews.blank.jsonl
```

Make a completed copy, assign an annotator ID and judge each method's displayed evidence. Set `context_supported` for factual support of the context explanation, `trace_consistent` for agreement of the trace explanation with the recorded requirements and decision, and `unsupported_claim` when the language introduces an unsupported fact. Leave unknown fields null. The kit includes the actual context, selection, constraints and scores for inspection. It is a structured JSON review file rather than part of the blind image form.

```bash
python -m ads_nav.study evaluate --decisions results/final_study/snei/decisions.jsonl --labels data/annotations.completed.jsonl --reviews data/explanation_reviews.completed.jsonl --output results/human_review/reviewed_metrics.json
```

Reviewers still need the corresponding image to assess factual support. The method specific verdicts are averaged within source scenes. A single verdict is never automatically reused across all methods. Caption and context explanation similarity remain separate from these human judgments.

## Question answering

Questions are optional additional probes. Each model input contains an ID, category and question without an answer. The independent `qa` label has the same ID and category plus the expected canonical answer. Model answers can be booleans, integers, strings or lists of IDs. Exact matching is intentionally strict. Define canonical spelling and ordering for list answers in the question. Missing answers count as unsuccessful rather than disappearing from the denominator.

Do not derive comparison question answers automatically from the same planner being evaluated. A question such as which route interrupts the conversation less requires independent evidence. Object questions cannot establish reliable identity association without identifiable roster entities. Unanswerable questions should have unknown labels and are excluded.

## Personalization evaluation

The supplied seventeen instructions define the current supported interface and explicit rejection behavior. They are an authored contract suite, not evidence of broad language understanding. The matched experiment repeats these instructions across selected scenes while holding context fixed. It compares intermediate profile fields, route decisions and latency.

Construct a held out paraphrase suite independently for a language generalization claim. Include supported positive requests, combined route and space preferences, ambiguous instructions, contradictions, negations, unsupported conditions and requests beyond the profile bounds. Expected outcomes can explicitly be rejection. Use the same starting profile for each trial rather than accumulating previous instructions.

Report unique source scenes separately from instruction trials. Do not describe seventeen instructions on five images as eighty five independent scenes. Report preference induced changes among scenes with multiple eligible alternatives and changes caused by buffer adjustments separately in the analysis.

## Proposed result organization

Use one table for social context and requirement inference, one for independent decision quality, one for language and explanation review, and one for bounded instruction interpretation. Preserve a separate implementation correctness table for authored tests. Historical SNEI action label agreement can remain an auxiliary descriptive table, clearly labeled as proxy agreement.

Do not claim superiority when the relevant labels are absent. Do not replace unknown judgments with your own verifier outputs to fill a table.


## Original dataset or manual references

Use `python -m ads_nav.references` to export original SNEI targets and evaluate dataset references, manually supplied references, or both. The [final runbook](FINAL_STUDY.md) records the final commands and provenance. The original study evaluator remains available for compatibility.


## Current validity analysis

The final study adds declared hallway route sets independently specified by scene factors. Use exact eligible-set agreement alongside false admissions and exclusions. Preference-induced choice changes require availability and the starting choice for interpretation. The shared predicted-core SNEI audit applies one set of requirements to each method's moving choices, while method-local flags remain trace diagnostics. Report wait counts as well as moving-route denominators. See the final study runbook for the verdicts, source files and parameter sweep.
