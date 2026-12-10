#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
out="${1:-results/final_study}"
parquet=data/raw/batch2/train-00000-of-00001.parquet
context=data/study_kit/context.strict.recovered.jsonl
trials=data/study_kit/instruction_predictions.retry3.jsonl
study() { python -m ads_nav.study "$@"; }

mkdir -p "$out"
python -m pytest -q | tee "$out/tests.txt"
study export-snei --parquet "$parquet" --output "$out/audit"
study run --scenes "$context" --profile configs/balanced.json --output "$out/snei"
python -m ads_nav.references export-snei --parquet "$parquet" --scenes "$out/audit/scenes.jsonl" --output "$out/references"
language_args=(--language)
if [[ -n "${ADS_BERT_MODEL:-}" ]]; then
  language_args+=(--bert-model "$ADS_BERT_MODEL")
fi
python -m ads_nav.references evaluate --decisions "$out/snei/decisions.jsonl" \
  --dataset-labels "$out/references/references.dataset.jsonl" "${language_args[@]}" --output "$out/snei/evaluation"
study run --scenes examples/scenes.jsonl --profile configs/balanced.json --output "$out/controlled"
python -m ads_nav.references evaluate --decisions "$out/controlled/decisions.jsonl" \
  --manual-labels examples/route_acceptability.jsonl --output "$out/controlled/evaluation"
study instructions --cases examples/instructions.jsonl --output "$out/instruction_contract.json"
study instructions --cases examples/instructions_challenge.jsonl --output "$out/instruction_challenge.json"
for interpreter in deterministic vlm; do
  study run --scenes "$trials" --interpreter "$interpreter" --output "$out/instructions_$interpreter"
done
study compare-instructions --deterministic "$out/instructions_deterministic/decisions.jsonl" \
  --vlm "$out/instructions_vlm/decisions.jsonl" --cases examples/instructions.jsonl \
  --output "$out/instruction_comparison.json"
python scripts/personalization_effects.py --context "$context" --output "$out"
python scripts/evaluate_validity.py --output "$out"
