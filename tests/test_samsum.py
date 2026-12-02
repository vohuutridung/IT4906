"""Regression checks for switching between SAMSum and the medical experiment."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from IT4906.config import load_config
from IT4906.de.data import render_prompt, task_samples
from IT4906.de.fitness import FitnessEvaluator
from IT4906.de.target_llm import DEFAULT_TARGET_MODELS, resolve_target_config


class SAMSumTests(unittest.TestCase):
    def test_order_and_held_out_references(self):
        cfg = load_config(task="samsum")
        data = cfg["data"]
        dev = [{"dialogue": f"Dialogue {i}", "summary": f"Reference {i}"} for i in range(203)]
        test = [{"dialogue": "Held-out dialogue", "summary": "Held-out reference"}]

        def load(dataset_id, *, split, streaming):
            self.assertEqual(dataset_id, "knkarthick/samsum")
            self.assertTrue(streaming)
            return {"validation": dev, "test": test}[split]

        with patch("datasets.load_dataset", side_effect=load):
            samples = list(task_samples(data, data["split"], data["num_samples"]))
            self.assertEqual([s.text for s in samples], [r["dialogue"] for r in dev[:200]])
            sample, = task_samples(data, data["test_split"], None)
        self.assertIsNone(sample.image)
        self.assertEqual(render_prompt("Summarize.", sample), "Summarize.\n\nHeld-out dialogue")
        self.assertEqual(sample.reference, "Held-out reference")
        for kind, filename in (("human", "prompts.txt"), ("gpt", "prompts_auto.txt")):
            pool = Path(cfg["prompt_pool"][kind])
            self.assertEqual(pool, Path("data/samsum") / filename)
            self.assertEqual(len(set(pool.read_text().splitlines())), 10)

    def test_profile_switches_provider_and_dataset(self):
        target = load_config(task="samsum")["target_llm"]
        self.assertEqual(resolve_target_config(target)["model_id"], "Qwen/Qwen3.5-4B")
        env = {"EVOLUTION_LLM_BASE_URL": "https://example.invalid", "EVOLUTION_LLM_API_KEY": "fixture"}
        with patch.dict("os.environ", env):
            api = resolve_target_config({**target, "provider": "openai"})
        self.assertEqual(api["model_id"], "Qwen3.5-4B")
        self.assertFalse(api["extra_body"]["chat_template_kwargs"]["enable_thinking"])
        medical = load_config(task="med_findings_gen")
        self.assertEqual(medical["data"]["split"], "val")
        self.assertTrue(medical["evaluation"]["include_bleu"])
        self.assertEqual(resolve_target_config({**medical["target_llm"], "provider": "local"})["model_id"],
                         DEFAULT_TARGET_MODELS["local"])

    def test_fitness_uses_all_three_rouges_and_counts_empty_outputs(self):
        cfg = load_config(task="samsum")
        with tempfile.TemporaryDirectory() as tmp:
            metric = FitnessEvaluator(cfg["fitness"], tmp)
            bert = Mock()
            bert.score.return_value = (None, None, np.array([0.8]))
            with patch.object(metric, "_ensure_bertscore", return_value=bert):
                scores = metric.score("Summarize.", ["a b c", ""], ["a c b", "x"])
                self.assertAlmostEqual(scores["rouge1_f1"], 0.5)
                self.assertAlmostEqual(scores["rouge2_f1"], 0)
                self.assertAlmostEqual(scores["rougeL_f1"], 1 / 3)
                self.assertAlmostEqual(scores["bertscore_f1"], 0.4)
                self.assertAlmostEqual(scores["fitness"], 0.5 * (0.5 + 0 + 1 / 3) / 3 + 0.5 * 0.4)
                cached = metric.score("Summarize.", ["a b c", ""], ["a c b", "x"])
                self.assertEqual(scores, cached)
                bert.score.assert_called_once()
                empty = metric.score("Summarize.", ["", ""], ["a c b", "x"])
                self.assertEqual(empty["fitness"], 0)


if __name__ == "__main__":
    unittest.main()
