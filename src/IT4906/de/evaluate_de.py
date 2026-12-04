"""Evaluate a frozen EvoPrompt-DE result on the held-out test split."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

import torch

from ..config import add_config_arguments, load_config
from .artifacts import write_json, write_text_atomic
from .data import DEFAULT_DATASET_ID, held_out_window, render_prompt, task_samples
from .fitness import check_metric_dependencies, make_fitness_evaluator
from .progress import progress_stage
from .run_de import load_env, set_seed
from .target_llm import TargetLLM, resolve_target_config, target_result_config


def evaluate(
    run_dir: Path,
    config_path: Path | None,
    data_root: str | None,
    limit: int | None,
    *,
    task: str | None = None,
    target_gpus: int | None = None,
    target_batch_size: int | None = None,
) -> dict:
    if limit is not None and limit < 1:
        raise ValueError("--num-samples phải lớn hơn 0.")
    if target_batch_size is not None and target_batch_size < 1:
        raise ValueError("--target-batch-size phải là số nguyên dương.")

    best = json.loads((run_dir / "best_prompt.json").read_text(encoding="utf-8"))
    prompt = best["best_prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("best_prompt.json không chứa prompt hợp lệ.")
    if "run_id" in best:
        snapshot = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        if any(snapshot[key] != best[key] for key in ("run_id", "run_fp")):
            raise ValueError("best_prompt.json và run_config.json thuộc hai run khác nhau.")
        config = snapshot["config"]
    else:
        print(f"[test] Run cũ chưa có snapshot, dùng cấu hình {config_path}")
        config = load_config(config_path, task=task)

    if task is not None and config.get("task", "med_findings_gen") != task:
        raise ValueError(f"Saved run is for a different task than {task!r}.")
    include_bleu = config.get("evaluation", {}).get("include_bleu", True)
    check_metric_dependencies(config["fitness"], include_bleu=include_bleu)
    data = dict(config["data"])
    test_split, test_offset, test_cap = held_out_window(data, data.get("num_samples", 200))
    sample_limit = limit
    if test_cap is not None:
        sample_limit = test_cap if limit is None else min(limit, test_cap)
    selection_split = data.get("split", "val")
    dataset_dir = data_root or data.get("dataset_dir")
    data["dataset_dir"] = dataset_dir
    dataset_id = data.get("dataset_id", DEFAULT_DATASET_ID)
    eval_dir = run_dir / ("test_eval" if limit is None else f"test_eval_first_{limit}")
    set_seed(int(config.get("seed", 5)))

    target_cfg = config["target_llm"].copy()
    if target_batch_size is not None:
        if target_cfg.get("provider", "local") != "local":
            raise ValueError("--target-batch-size chỉ dùng cho Target LLM local.")
        target_cfg["batch_size"] = target_batch_size
    target_cfg = resolve_target_config(target_cfg, config.get("evolution_llm"))
    if target_gpus is not None:
        target_cfg["num_gpus"] = target_gpus
    # Tách cache test khỏi các mẫu validation và khỏi các cấu hình target khác.
    cache_key = json.dumps([data, target_result_config(target_cfg)], sort_keys=True)
    cache_path = eval_dir / "cache" / hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
    print(f"[test] source={dataset_dir or dataset_id} split={test_split} offset={test_offset} limit={sample_limit} "
          f"target={target_cfg['provider']}/{target_cfg['model_id']}", flush=True)
    target = TargetLLM(target_cfg, str(cache_path))
    metric = make_fitness_evaluator(config["fitness"], str(cache_path), data=data, test=True)
    samples = task_samples(data, test_split, sample_limit, offset=test_offset)
    rows = []
    with progress_stage("[test] đọc mẫu và sinh output"):
        while batch := list(islice(samples, target.parallel_batch_size)):
            try:
                pairs = [(render_prompt(prompt, sample), sample) for sample in batch]
                predictions = target.generate_batch(pairs)
                rows.extend(
                    {"sample_idx": sample.idx, "prediction": prediction, "reference": sample.reference}
                    for sample, prediction in zip(batch, predictions, strict=True)
                )
            finally:
                for sample in batch:
                    sample.close_image()
            if len(rows) == len(batch) or len(rows) % (target.parallel_batch_size * 10) == 0:
                print(f"[test] đã có output cho {len(rows)} mẫu", flush=True)
    if not rows:
        raise ValueError("Không tìm thấy mẫu trong split test.")
    del target
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    with progress_stage(f"[test] lưu {len(rows)} dự đoán vào predictions.jsonl"):
        write_text_atomic(eval_dir / "predictions.jsonl", "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in rows
        ))
    cands = [row["prediction"] for row in rows]
    refs = [row["reference"] for row in rows]
    scores = metric.score(prompt, cands, refs, progress="[test fitness]")
    report = {
        "run_id": best.get("run_id"),
        "dataset_id": dataset_id,
        "dataset_dir": dataset_dir,
        "split": test_split,
        "num_samples": len(rows),
        "sample_limit": sample_limit,
        "test_offset": test_offset,
        "best_prompt": prompt,
        "selection_split": selection_split,
        "selection_fitness": best.get("best_fitness"),
        "target_llm": target_cfg,
        "fitness_config": config["fitness"],
        "metrics": dict(scores),
    }
    if include_bleu:
        from sacrebleu.metrics import BLEU
        bleu = BLEU()
        with progress_stage(f"[test] tính corpus BLEU trên {len(rows)} mẫu"):
            report["metrics"]["bleu"] = bleu.corpus_score(cands, [refs]).score
        report["bleu_signature"] = str(bleu.get_signature())
    write_json(eval_dir / "metrics.json", report)
    print(f"[test] metrics={report['metrics']} → {eval_dir / 'metrics.json'}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    add_config_arguments(parser)
    parser.add_argument("--data-root")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--target-gpus", type=int, choices=(1, 2), help="số GPU chạy Target LLM local")
    parser.add_argument("--target-batch-size", type=int, metavar="N", help="số mẫu mỗi batch trên mỗi GPU của Target LLM local")
    args = parser.parse_args()
    load_env()
    evaluate(
        args.run_dir, args.config, args.data_root, args.num_samples,
        task=args.task, target_gpus=args.target_gpus, target_batch_size=args.target_batch_size,
    )


if __name__ == "__main__":
    main()
