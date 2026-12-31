"""Offline checks for the recovered generation and evaluation pipeline."""
import csv
import importlib.util
import itertools
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

def load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

generation = load_module("generation", "src/generate_stories_groq_rate_safe.py")
prepare = load_module("prepare", "src/prepare_full_generation_108.py")
rubric = load_module("rubric", "scripts/02_evaluar_rubrica_108_groq_FIX_429_V2.py")
stats = load_module("stats", "scripts/03_generar_estadisticas_y_tablas.py")


class PipelineTests(unittest.TestCase):
    def test_story_length(self):
        self.assertEqual(prepare.replace_length("entre 600 y 800 palabras aproximadamente", "550 y 750"),
                         "entre 550 y 750 palabras aproximadamente")

    def test_filters(self):
        row = {"scenario_id": "LOCAL_01", "config": "rag", "seed": "42"}
        self.assertTrue(generation.row_matches(row, None, generation.normalize_filter("rag,base"), {"42"}))
        self.assertFalse(generation.row_matches(row, None, {"base"}, None))

    def test_rubric_normalization(self):
        data = dict.fromkeys(rubric.SCORE_FIELDS, 4)
        self.assertEqual(rubric.normalize_eval(data)["overall_score"], 4.0)
        data["canonical_coherence"] = 9
        self.assertEqual(rubric.normalize_eval(data)["canonical_coherence"], 5.0)

    def test_experimental_matrix(self):
        with (ROOT / "results/generation/evaluation_scores_108.csv").open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        scenarios = {r["scenario_id"] for r in rows}
        expected = set(itertools.product(scenarios, ("base", "rag", "rag_revision"), ("42", "123", "2026")))
        actual = {(r["scenario_id"], r["config"], r["seed"]) for r in rows}
        self.assertEqual(len(scenarios), 12)
        self.assertEqual(len(rows), 108)
        self.assertEqual(len(actual), 108)
        self.assertEqual(actual, expected)
        for row in rows:
            self.assertTrue(1 <= float(row["overall_score"]) <= 5)

    def test_recorded_means(self):
        with (ROOT / "results/generation/evaluation_scores_108.csv").open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        for config, expected in {"base": 4.683333, "rag": 4.522222, "rag_revision": 4.594444}.items():
            values = [float(r["overall_score"]) for r in rows if r["config"] == config]
            self.assertEqual(len(values), 36)
            self.assertAlmostEqual(sum(values) / len(values), expected, places=6)


if __name__ == "__main__":
    unittest.main()
