"""Entrypoint: python -m IT4906.de.run_de --task samsum [--smoke]

--smoke: tối đa 5 sample, quần thể 4 prompt, 1 thế hệ.
"""

from __future__ import annotations

import argparse
import random

import yaml

from ..config import DEFAULT_TARGET_MODELS, add_config_arguments, load_config
from .evolution_llm import DEFAULT_EVOLUTION_MODELS, EvolutionLLM


def load_env() -> None:
    """Nạp biến môi trường từ file `.env` ở thư mục chạy (nếu có python-dotenv).

    base_url + api_key của các LLM KHÔNG hardcode vào code/repo (chỉ dẫn
    Dũng 2026-11-13) — điền vào `.env` (đã git-ignore); thiếu dotenv thì biến
    môi trường vẫn đọc được nếu đã export thủ công."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        print("[env] chưa cài python-dotenv — bỏ qua .env, dùng biến môi trường có sẵn")
        return
    loaded = load_dotenv()
    if loaded:
        print("[env] đã nạp .env")


def set_seed(seed: int) -> None:
    """Khớp `utils.set_seed` code gốc: seed toàn cục random + numpy + torch."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="EvoPrompt DE")
    add_config_arguments(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="5 sample × 1 thế hệ")
    mode.add_argument("--check-evolution-api", action="store_true", help="gọi thử API Evolution LLM một lần")
    parser.add_argument("--val-num-samples", type=int, metavar="N", help="dùng N mẫu đầu của tập validation")
    parser.add_argument("--target-gpus", type=int, choices=(1, 2), help="số GPU chạy Target LLM local")
    parser.add_argument("--target-batch-size", type=int, metavar="N", help="số mẫu mỗi batch trên mỗi GPU của Target LLM local")
    parser.add_argument("--target-provider", choices=tuple(DEFAULT_TARGET_MODELS), help="chọn provider của Target LLM")
    parser.add_argument("--target-model-id", metavar="ID", help="ghi đè model_id của Target LLM")
    parser.add_argument(
        "--evolution-provider", choices=tuple(DEFAULT_EVOLUTION_MODELS),
        help="chọn provider của Evolution LLM",
    )
    parser.add_argument(
        "--evolution-model-id", metavar="ID", help="ghi đè model_id của Evolution LLM",
    )
    parser.add_argument(
        "--set", nargs=2, action="append", metavar=("KEY", "VALUE"),
        help="ghi đè config, VD: --set data.num_samples 50",
    )
    args = parser.parse_args()
    if args.val_num_samples is not None and args.val_num_samples < 1:
        parser.error("--val-num-samples phải là số nguyên dương.")
    if args.target_batch_size is not None and args.target_batch_size < 1:
        parser.error("--target-batch-size phải là số nguyên dương.")
    if args.evolution_model_id is not None and not args.evolution_model_id.strip():
        parser.error("--evolution-model-id cần một ID model.")
    if args.target_model_id is not None and not args.target_model_id.strip():
        parser.error("--target-model-id cần một ID model.")

    load_env()

    cfg = load_config(args.config, task=args.task)

    for key, value in args.set or []:
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(value)  # cast kiểu theo YAML

    if args.evolution_provider is not None:
        cfg["evolution_llm"]["provider"] = args.evolution_provider
    if args.evolution_model_id is not None:
        cfg["evolution_llm"]["model_id"] = args.evolution_model_id

    if args.check_evolution_api:
        from openai import APIStatusError, OpenAIError

        evolution_cfg = cfg["evolution_llm"]
        if evolution_cfg.get("provider") == "local":
            parser.error("--check-evolution-api chỉ dùng cho provider openai hoặc openrouter.")
        try:
            evolution = EvolutionLLM(evolution_cfg)
            evolution.check_api()
        except APIStatusError as err:
            parser.exit(1, f"[evolution] API lỗi HTTP {err.status_code} ({type(err).__name__})\n")
        except OpenAIError as err:
            parser.exit(1, f"[evolution] API lỗi: {type(err).__name__}\n")
        except (RuntimeError, ValueError) as err:
            parser.exit(1, f"[evolution] API lỗi: {err}\n")
        print(f"[evolution] API OK — provider={evolution.provider} model={evolution.model_id}")
        return

    if args.target_provider is not None:
        cfg["target_llm"]["provider"] = args.target_provider
    if args.target_model_id is not None:
        cfg["target_llm"]["model_id"] = args.target_model_id
    if args.target_gpus is not None:
        cfg["target_llm"]["num_gpus"] = args.target_gpus
    if args.target_batch_size is not None:
        if cfg["target_llm"].get("provider", "local") != "local":
            parser.error("--target-batch-size chỉ dùng cho Target LLM local.")
        cfg["target_llm"]["batch_size"] = args.target_batch_size
    if args.val_num_samples is not None:
        cfg["data"]["num_samples"] = args.val_num_samples

    if args.smoke:
        cfg["data"]["num_samples"] = min(5, int(cfg["data"].get("num_samples", 200)))
        cfg["de"]["iterations"] = 1
        # N phải >= 4: donors cần 3 prompt khác target (code gốc choice 3, replace=False)
        cfg["de"]["population_size"] = 4

    from .de_loop import DERunner

    set_seed(int(cfg.get("seed", 5)))
    default_dir = f"runs/{args.task}/de" if args.task else "runs/de"
    out_dir = cfg["de"].get("cache_dir", default_dir)
    if args.smoke:
        out_dir = out_dir.rstrip("/") + "_smoke"

    runner = DERunner(cfg, out_dir)
    runner.run()


if __name__ == "__main__":
    main()
