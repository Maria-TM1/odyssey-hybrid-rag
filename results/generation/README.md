# Historical generation evaluation data

The CSV files are taken from the final thesis results. The 108-row rubric
file retains experiment IDs, configuration, seed, target cantos, scores,
tier and judge model; free-text comments, violations and timestamps are
excluded. The LudicMetrics sample excludes character names and error text.
No generated narrative text or original corpus is included.

Reproduce the rubric statistics from the recorded overall scores:

```bash
python -m pip install -r requirements-analysis.txt
python scripts/03_generar_estadisticas_y_tablas.py --input results/generation/evaluation_scores_108.csv --output-dir outputs/recomputed_stats
```

All four statistical CSV tables were reproduced using SciPy 1.17.0.
Two recorded overall scores differ from the arithmetic mean of the five
component scores; the evaluator accepts an explicit overall score supplied
by the judge. Historical values remain unchanged to reproduce the original
analysis. This is a measurement limitation, not a new experiment.

The complementary LudicMetrics evaluation is exploratory (12 stories).
Its original external library and narrative inputs are not distributed here.
