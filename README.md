# Socially appropriate route selection with bounded user preferences

Social context determines which of the offered routes the robot can consider. A bounded side or comfort preference helps choose among the remaining options. The planner records the candidates, core exclusions, optional comfort costs and decision reason.

## Reproduce the final study

Run from the project root. This version replays the supplied cached Qwen2-VL context and instruction outputs.

```bash
python -m pip install -e '.[dev,evaluation,vision]'
python -m nltk.downloader wordnet omw-1.4
ADS_BERT_MODEL=models/bert-base-uncased bash scripts/run_final_study.sh results/final_study
```

Run the same command without the environment variable to compute the Table II and III lexical scores without BERTScore. Use a different output directory to preserve the previous run. To run only the portable demo without the model or dataset:

```bash
PYTHONPATH=src python -m ads_nav.study run --scenes examples/scenes.jsonl --output results/my_demo
```

## Start here

- [Final runbook](docs/FINAL_STUDY.md) explains the commands, outputs, decisions, evidence and file roles.
- [Design](docs/DESIGN.md), [evaluation protocol](docs/EVALUATION.md), and [portability](docs/PORTABILITY.md) describe the assumptions, independent labeling and data/model contracts.
- [Walkthrough](writeup/project_walkthrough.md) explains the system step by step and links the inputs, scripts, and outputs of each experiment. [Current commands](commands.md) include the document builds.
- [Final report](writeup/final_report.pdf) and [presentation](writeup/social_navigation_final.pptx) use the outputs under [results/final_study](results/final_study). Every slide includes speaker notes.

The cached replay covers 678 unique SNEI images. The strict planner retains multiple eligible moving routes on 139 images. Right, left, extra personal space and combined instructions change 108, 38, 78 and 137 selections respectively. Each paired comparison preserves the eligible set. A 48-trial hallway suite tests declared route sets and exposes an interaction-distance cutoff failure. A shared SNEI rule audit and route-weight sweep show how the comparisons depend on the input and ranking assumptions. Independent human ratings of real-scene route acceptability and fresh Qwen inference remain uncollected for this final replay.

The [archive index](../ADS_old/ARCHIVE_INDEX.md) lists earlier outputs and command notebooks moved to ADS_old with their relative paths preserved. The [final runbook](docs/FINAL_STUDY.md) identifies the authoritative input and output paths for the writeup.
