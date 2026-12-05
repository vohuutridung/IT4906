"""Regression checks for classification and same-split captioning evaluation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from IT4906.config import load_config
from IT4906.de.artifacts import write_json
from IT4906.de.data import Sample, held_out_window, render_prompt, task_samples
from IT4906.de.de_loop import run_fingerprint
from IT4906.de.evaluate_de import evaluate
from IT4906.de.fitness import make_fitness_evaluator
from IT4906.de.target_llm import TargetLLM, resolve_target_config


class AddedTaskTests(unittest.TestCase):
    def test_classification_dev_and_test_splits(self):
        for task, dataset, column, test_split, last_label in (
            ("sst2", "stanfordnlp/sst2", "sentence", "validation", "positive"),
            ("agnews", "wangrongsheng/ag_news", "text", "test", "Sci/Tech"),
        ):
            with self.subTest(task=task), patch("datasets.load_dataset") as load:
                data = load_config(task=task)["data"]
                last_id = len(data["label_names"]) - 1
                load.return_value = [{column: f"Text {i}", "label": last_id} for i in range(60)]
                dev = list(task_samples(data, data["split"], data["num_samples"]))
                self.assertEqual([item.idx for item in dev], list(range(50)))
                self.assertEqual(dev[0].reference, last_label)
                load.assert_called_once_with(dataset, split="train", streaming=True)
                self.assertEqual(held_out_window(data, len(dev)), (test_split, 0, None))

    def test_accuracy_and_macro_f1_with_invalid_outputs(self):
        cfg = load_config(task="agnews")
        with tempfile.TemporaryDirectory() as tmp:
            scorer = make_fitness_evaluator(cfg["fitness"], tmp, data=cfg["data"])
            scores = scorer.score("Classify.", ['**Topic: Tech**', '"SPORTS".', "World or Business", ""],
                                  ["Sci/Tech", "Sports", "World", "Business"])
        self.assertEqual(scores, {"accuracy": 0.5, "macro_f1": 0.5, "fitness": 0.5})

    def test_agnews_label_format_changes_model_input_and_invalidates_old_run(self):
        cfg = load_config(task="agnews")
        target_cfg = resolve_target_config(cfg["target_llm"])
        old_target_cfg = {k: v for k, v in target_cfg.items() if k != "output_instruction"}
        sample = Sample(0, {}, None, "Business", text="Stock prices fell today.")
        prompt = render_prompt("Give the main topic, then choose a category.", sample)

        with tempfile.TemporaryDirectory() as tmp, patch.object(TargetLLM, "_load_local"):
            target = TargetLLM(target_cfg, tmp)
            old_target = TargetLLM(old_target_cfg, tmp)
            self.assertNotEqual(target.cache_path, old_target.cache_path)
            for for_api in (False, True):
                message, = target._messages(prompt, sample, for_api=for_api)
                self.assertEqual(message["content"], f"{prompt}\n\n{target_cfg['output_instruction']}")

        self.assertNotEqual(run_fingerprint({**cfg, "target_llm": target_cfg}),
                            run_fingerprint({**cfg, "target_llm": old_target_cfg}))

    def test_flickr_holdout_rejects_overlapping_dev(self):
        data = load_config(task="flickr30k")["data"]
        self.assertEqual(held_out_window(data, 50), ("test", 50, 10000))
        with self.assertRaisesRegex(ValueError, "overlap"):
            held_out_window(data, 51)

    def test_flickr_test_keeps_the_five_references_and_original_row_indices(self):
        cfg = load_config(task="flickr30k")

        def dataset(*args, **kwargs):
            return ({"image": Image.new("RGB", (2, 2)),
                     "caption": [f"Reference {i}-{j}" for j in range(5)]} for i in range(53))

        class FakeTarget:
            parallel_batch_size = 2

            def __init__(self, config, cache_dir):
                pass

            def generate_batch(self, pairs):
                for prompt, sample in pairs:
                    self_case.assertEqual(prompt, "Write a caption.")
                    self_case.assertIsInstance(sample.image, Image.Image)
                return ["Caption"] * len(pairs)

        self_case = self
        with tempfile.TemporaryDirectory() as tmp, patch("datasets.load_dataset", side_effect=dataset), \
                patch("IT4906.de.evaluate_de.TargetLLM", FakeTarget), \
                patch("IT4906.de.evaluate_de.check_metric_dependencies"), \
                patch("IT4906.de.evaluate_de.make_fitness_evaluator") as make_metric:
            make_metric.return_value.score.return_value = {"cider": 1.2, "fitness": 1.2}
            run_dir = Path(tmp)
            run = {"run_id": "fixture", "run_fp": "fixture"}
            write_json(run_dir / "best_prompt.json", {**run, "best_prompt": "Write a caption."})
            write_json(run_dir / "run_config.json", {**run, "config": cfg})
            report = evaluate(run_dir, None, None, 2, task="flickr30k")
            rows = [json.loads(row) for row in (run_dir / "test_eval_first_2" / "predictions.jsonl")
                    .read_text(encoding="utf-8").splitlines()]
            self.assertEqual(report["num_samples"], 2)
            self.assertEqual([row["sample_idx"] for row in rows], [50, 51])
            self.assertEqual(rows[0]["reference"], [f"Reference 50-{j}" for j in range(5)])
            self.assertEqual(make_metric.return_value.score.call_args.args[2], [row["reference"] for row in rows])
            self.assertTrue(make_metric.call_args.kwargs["test"])
