# Final study runbook and evidence inventory

The final study tests two distinct decisions. The fixed core determines which routes remain eligible given observed occupancy and social context. The ranking policy uses user preferences to choose among them. A scenario can have several socially acceptable choices. Recorded robot actions and internal rule flags answer different questions from independent route judgments.

## Exact evaluation run

From the ADS project directory:

```bash
python -m pip install -e '.[dev,evaluation,vision]'
python -m nltk.downloader wordnet omw-1.4
ADS_BERT_MODEL=models/bert-base-uncased bash scripts/run_final_study.sh results/final_study
```

The completed run used the local Python environment with the dependencies already installed. It additionally set `OMP_NUM_THREADS=2` through the script default. The project reuses `data/raw/batch2/train-00000-of-00001.parquet`, `data/study_kit/context.strict.recovered.jsonl`, and `data/study_kit/instruction_predictions.retry3.jsonl`. The last two are existing inference artifacts. No model weight download is needed to replay them. BERTScore is optional and uses `models/bert-base-uncased` locally. The `--language` scores use NLTK WordNet and OMW data. To replay without BERTScore, omit `ADS_BERT_MODEL`.

Model inference and replay are separate. Use a fresh output path for new inference because the cache identity includes source and prompt hashes. A CUDA check in the current session returned unavailable. Replay is on the recorded prompt/model conditions, including schema recovery. The main condition contains 584 valid Qwen contexts and 94 recovered records, several of which retain evidence for existence and captioning but abstain on group association. The five instruction images repeat 17 prompts each. Use the commands below when testing a model in an environment equipped for inference.

```bash
export PYTHONPATH=src
python -m ads_nav.study export-snei --parquet data/raw/batch2/train-00000-of-00001.parquet --output results/new_model/input
python -m ads_nav.study infer --scenes results/new_model/input/scenes.jsonl --output results/new_model/input/context.jsonl \
  --model-path models/Qwen2-VL-7B-Instruct --backend ads_nav.strict_context_backend:NavigationModel
python -m ads_nav.context_recovery --help
```

Inspect the model manifest and handle invalid predictions with the conservative recovery procedure below before planning. Use [portability](PORTABILITY.md) for the replacement backend, reference contracts and custom scenarios. Use the same scenario IDs, candidate geometry, start profile, instructions and model output scope for paired comparisons.

## Results and input files

| Path under ADS | Role |
| --- | --- |
| `scripts/run_final_study.sh` | Executes tests, export, all evaluator calls, instruction runs and paired preference study in order. Run with a fresh destination to preserve another result. |
| `scripts/personalization_effects.py` | Expands four interventions, runs strict and strict personalized on matched scenes, asserts equal eligible sets, and writes counts and transitions. Run from ADS with `PYTHONPATH=src python scripts/personalization_effects.py --context data/study_kit/context.strict.recovered.jsonl --output results/my_preference_run`. |
| `examples/scenes.jsonl` | Nineteen controlled fixtures. Includes fixed-geometry hallway scenes, boundary and uncertainty probes, explicit groups, an unrelated person and metric photo roles. |
| `examples/route_acceptability.jsonl` | Fifteen authored route-set assessments with explicit rationales and unresolved judgments. Supply as `--manual-labels` to `ads_nav.references evaluate`. The evaluator never feeds labels into planning. |
| `examples/instructions.jsonl` | Seventeen supported-language and rejection contract cases. Used for both cached interpreters. |
| `examples/instructions_challenge.jsonl` | Eight additional parser probes with independent expected fields or rejection. Used to inspect robustness to colloquial requests and out-of-scope clauses. |
| `data/study_kit/context.strict.manifest.json` | Cached strict inference prompt, model revision, source hash, errors and provenance. |
| `data/study_kit/context.strict.recovered.recovery.json` | Recovery action and raw-response hash per repaired context. |
| `data/study_kit/instruction_predictions.retry3.manifest.json` | Cached matched-instruction model configuration and inference errors. |
| `results/final_study/tests.txt`, `run.log` | Unit/regression suite and full run log. |
| `results/final_study/audit/audit.json` | Counts for raw rows, duplicates, bearings, missing positions and unknown engagements. Other audit files include scene export, image files and a blank annotation kit. |
| `results/final_study/references/references.manifest.json` | Conversion policy, covered fields, unmapped categories and source hashes. Original annotation JSON and converted evaluation rows are separate JSONL files. |
| `results/final_study/snei/decisions.jsonl` | Five methods on the same 678 cached contexts and route bank. Each decision carries structured context, costs, geometry evidence and rules. The sibling manifest pins the policy and code hashes. |
| `results/final_study/snei/evaluation/metrics.dataset.json` | Existence accuracy and confusion counts, coarse action agreement, BLEU-1–4, METEOR, ROUGE-L and optional BERTScore. Null or absent measures indicate missing reference support. |
| `results/final_study/controlled/evaluation/metrics.manual.json` | Results on the authored route rubric. Selected acceptability is 13/13 for strict and strict personalized, 11/13 for soft personalized, and 9/13 for geometry and personal. |
| `results/final_study/controlled/decisions.jsonl` | Per-method decisions for all controlled fixtures. Filter on the four hallway IDs, `near_left`, `space_buffer` or `metric_photography` for the principal examples. |
| `results/final_study/instructions_{deterministic,vlm}/decisions.jsonl` | Matched interpreter decisions, interpreted fields and failures. Includes fixed reference context for every paired request. |
| `results/final_study/instruction_{contract,challenge,comparison}.json` | Parser contract and challenge scores and the matched cached VLM comparison. It reports 85 trials from five scenes and route/profile agreement separately. |
| `results/final_study/preference_inputs.jsonl` | Four side/comfort intervention trials per cached source. |
| `results/final_study/preference_effects/summary.json` | Paired counts and transitions for all 2,712 trials. Companion decisions show why a specific route changed. |
| `writeup/build_presentation.py` | Reads canonical result files and updates native PowerPoint shapes and notes using the draft's package template in `writeup/assets`. |
| `writeup/final_report.tex`, `writeup/final_report.pdf` | IEEE conference source and compiled submission with ten content pages and a bibliography page. |

## How the final design addresses the nine priorities

1. **Participant selection.** Resolved associations use roster IDs and represented-person counts. Unresolved IDs or groups are recorded and excluded from group grounding. The recovered model condition explicitly records when associations were dropped.
2. **Occupancy.** All bands use their actual frontal lane, and each rear sector is excluded from forward motion. The project tests these cases and metric segment intersections.
3. **Hard and soft policy.** Core geometry and hard social exclusions are fixed. Expanded cells or metric radii contribute comfort costs. An ineligible side request introduces no uniform preference penalty. The final study applies this policy without changing the legacy buffer grounding entry point.
4. **Ablations.** Geometry, personal, strict, strict personalized and soft personalized share identical observations. Compare the last two to isolate social enforcement. Compare strict against strict personalized on instructed rows to isolate preference adaptation.
5. **Audit.** The final run repeats source export and reference conversion. Twenty duplicate rows are removed. Three roster entities lack grounded positions, three have unknown engagement, and 152 have bearing conflicts.
6. **Controlled tests.** Symbolic boundary and rear-sector tests, disputed groups, sparse geometry, soft comfort reranking and partial-instruction failure exercise the contracts.
7. **Route reference cases.** The authored evaluation uses independent-from-planner labels and a known/unknown rubric. External real-scene reviewers and their judgments are still needed. Use the blind HTML form under the audit output and the human-only `ads_nav.study evaluate` command from the evaluation protocol when those labels exist.
8. **Personalization.** The study tests side, space, combined, wait, rejected and ambiguous inputs. A paired intervention shows when adaptation changes the choice while leaving eligibility fixed. The parser challenge tests familiar semantics in unfamiliar phrasing.
9. **Structured VLM.** Cached structured group, count, existence, type, caption and explanation outputs support replay. The evaluator includes typed group and participant F1, status/count accuracy and optional QA. Independent targets for these unmeasured SNEI fields remain absent.

## How to read outcomes

Geometry and personal produce the same decisions on SNEI because the symbolic core personal-space rule covers already occupied cells. Strict waits in 384 scenes, compared with 209 for geometry. Under the shared predicted-core audit, geometry, personal and soft personalized each select 190 flagged paths among 469 moving selections. Strict has zero flags among 294 under the same policy it enforces. This exposes an enforcement trade-off and cannot determine how many extra waits were warranted. The strict action-agreement proxy is 34.8% versus 40.9% for geometry.

Among the 139 scenes with more than one eligible move, right, left, extra space, and right plus space change 108, 38, 78 and 137 choices. The eligible lists remain invariant across all pairs. The combined request sometimes chooses left because right is unavailable and the comfort cost favors the left route. These results describe behavior under a shared cache and authored weights. The absolute wait count and the success rate of a preferred direction can change with another route bank, geometry or context model.

The parser matches the 17 contract prompts and 4/8 challenge prompts. On the cached five-image instruction comparison the VLM matches 42/85 expected outcomes. High route agreement can still arise from the same default or a small set of admissible routes. The comparison uses exact supported fields and distinguishes rejection from failure.

## Rebuild the writeup

```bash
cd /home/ybai07/Class/ADS
python writeup/build_report_evidence.py
python writeup/build_presentation.py
mkdir -p /tmp/ads-report-build
pdflatex -halt-on-error -output-directory=/tmp/ads-report-build writeup/final_report.tex
pdflatex -halt-on-error -output-directory=/tmp/ads-report-build writeup/final_report.tex
cp /tmp/ads-report-build/final_report.pdf writeup/final_report.pdf
```

The report uses the IEEE conference template from the draft. The abstract uses the requested GitHub placeholder link. The presentation uses the supplied proposal's warm cream, navy and terracotta palette, with Arial, simplified hallway diagrams, an early Takeaways slide, a labeled results chart, a Conclusions slide and spoken-English notes on all thirteen slides.

## Evidence without participant recruitment

The reporting hierarchy follows the research questions. Fixed-geometry activity contrasts test whether association changes the set. Matched left, right, comfort and combined requests test how a fixed set supports personalization. Dataset-existence and language references probe context outputs, while the instruction contract tests fields and rejection. None of the replay metrics estimates how people judge a route.

Run the validity analysis after the complete study has generated both SNEI and paired preference traces:

~~~bash
PYTHONPATH=src python scripts/evaluate_validity.py --output results/final_study
~~~

| Artifact under results/final_study/validity | Purpose |
| --- | --- |
| scenes.jsonl | Sixteen layouts with three repeated instruction settings each. Varies person spacing, interaction and bypass availability. |
| references.jsonl | Route sets declared from the scenario factors before running the planner. Wait is admissible when no offered movement is admissible. Labels contain no predictions or planner-calculated regions. |
| decisions.jsonl, manifest.json | Five paired methods with the same supplied context, goal and moving candidates, plus policy and source provenance. |
| summary.json, metrics.json | Set match, false admissions and exclusions, selected acceptability, conditional side fulfillment, and metric evaluator outputs. |
| snei_common_core.json | All methods' moving selections checked against the same predicted strict core. Includes scene provenance and bearing strata plus action label counts and confusion tables. |
| route_weight_sensitivity.json | Re-scores two side-only conditions at seven route preference weights. Verifies exact reproduction at the configured weight. |

At 1.9 m the strict policy recovers every declared route set. At 2.8 m it misses the center exclusion in all twelve conversation trials because of the 2.5 m association-distance heuristic. The test deliberately keeps the relationship fixed while changing spacing. This reveals an assumption worth revisiting with a richer context model. The test does not infer a new universal threshold. The 48 trials repeat 16 layouts.

Strict personalized fulfills 4 of 16 declared acceptable side requests in the metric suite. A 2.00 cost-unit preference can be outweighed by a 2.06 m detour. On the symbolic bank, either requested side reaches its availability ceiling at weight .50 and above. At the configured weight of 2, right is selected in 158/158 eligible trials and left in 119/119. Neutral selection counts are 50 and 81. Thus directional change counts have different denominators and starting points. The weight sweep measures model behavior under existing costs and does not optimize action agreement.

Straight represents 475/678 (70.1%) of the logged action labels. This is an in-sample prevalence reference for interpreting action-category agreement and provides no estimate of acceptability. Likewise, the shared-core audit measures compliance with a common predicted policy. The stratum counts show that activity-dependent changes concentrate in schema-valid records. Recovery status is not randomly assigned, so differences by stratum do not identify causal effects.

Future human work can assess whether the declared protections match social expectations in context. Reviewers should label each offered route independently after seeing the goal and spatial evidence, with an unknown option. Explanations can be shown after route labels are frozen. Separately elicited personal preferences can then be used to test which acceptable alternatives people actually favor.

## Provenance and feedback

The strict cached records and their raw inference files remain in data/study_kit. See context.strict.manifest.json and context.strict.recovered.recovery.json for exact provenance. For a fresh inference run, keep all new cache and manifest names together in a fresh directory. The repair command takes the original scene file, cache, inference manifest, and an output path. It preserves supported fields, abstains on invalid group associations, and emits a report and pending file. Inspect pending rows before treating the result as a complete run.

~~~bash
PYTHONPATH=src python -m ads_nav.context_recovery \
  --scenes results/new_model/input/scenes.jsonl \
  --cache results/new_model/input/context.cache.jsonl \
  --manifest results/new_model/input/context.manifest.json \
  --output results/new_model/input/context.recovered.jsonl
~~~

The final run records rejection evidence and chooses from a fixed candidate bank. It neither regenerates a route after rejection nor learns a user's preference from repeated decisions. The test-covered separate profile feedback capability remains in src/ads_nav/feedback.py. See the [walkthrough](../writeup/project_walkthrough.md) and the [archive index](../../ADS_old/ARCHIVE_INDEX.md).

After archival, a full replay in a fresh output directory passed all 112 tests. Reported scores and counts reproduced. BERTScore varied by less than 3e-10 at full precision, and parser timing varied between runs.

The generated evidence tables use the saved outputs listed in the [walkthrough](../writeup/project_walkthrough.md). The submission preserves the uploaded IEEE conference template and title block.
