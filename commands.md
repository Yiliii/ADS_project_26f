# Current ADS commands

Run from the project directory. The final workflow uses the local saved Qwen records.

~~~bash
python -m pip install -e '.[dev,evaluation,vision]'
python -m nltk.downloader wordnet omw-1.4
ADS_BERT_MODEL=models/bert-base-uncased bash scripts/run_final_study.sh results/my_replay
~~~

Saved submission results are under results/final_study. Use a different output name for a new replay. Read the [final runbook](docs/FINAL_STUDY.md) before running fresh inference, and the [walkthrough](writeup/project_walkthrough.md) to trace an experiment from inputs to results.

~~~bash
python writeup/build_report_evidence.py
python writeup/build_presentation.py
mkdir -p /tmp/ads-report-build
pdflatex -halt-on-error -output-directory=/tmp/ads-report-build writeup/final_report.tex
pdflatex -halt-on-error -output-directory=/tmp/ads-report-build writeup/final_report.tex
cp /tmp/ads-report-build/final_report.pdf writeup/final_report.pdf
pandoc writeup/project_walkthrough.md --pdf-engine=xelatex --output writeup/project_walkthrough.pdf
~~~
