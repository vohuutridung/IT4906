"""Chấm toàn bộ prompt_auto trên val, chọn p*, rồi đánh giá trên test."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from uuid import uuid4

from ..config import add_config_arguments, load_config


def select_prompt(cfg: dict, prompt_file: Path, out_dir: Path) -> dict:
    from ..de.artifacts import write_json
    from ..de.data import PROMPT_RENDER_VERSION
    from ..de.fitness import check_metric_dependencies, make_fitness_evaluator
    from ..de.prompt_search import evaluate_prompt, fingerprint, prepare_validation
    from ..de.target_llm import TargetLLM, resolve_target_config, target_result_config

    if cfg['target_llm'].get('provider', 'local') not in ('openai', 'local'):
        raise ValueError('target_llm.provider phải là openai hoặc local.')
    prompts = list(dict.fromkeys(
        line.strip() for line in prompt_file.read_text(encoding='utf-8').splitlines() if line.strip()
    ))
    if not prompts:
        raise ValueError(f'Pool prompt rỗng: {prompt_file}')
    check_metric_dependencies(cfg['fitness'])
    data = cfg['data']
    target_cfg = resolve_target_config(cfg["target_llm"], cfg.get("evolution_llm"))
    split = data.get("split", "val")
    samples, validation_samples = prepare_validation(data, 200)
    identity = {
        'data': data, 'target': target_result_config(target_cfg),
        'render': PROMPT_RENDER_VERSION,
        'samples': [s.identity() for s in samples],
    }
    # Cache tách theo dữ liệu/target; đổi metric có thể dùng lại Findings đã sinh.
    cache_dir = out_dir / 'cache' / fingerprint(identity)
    run_fp = fingerprint({'identity': identity, 'fitness': cfg['fitness'], 'prompts': prompts,
                          'seed': cfg.get('seed', 5)})
    snapshot_path = out_dir / 'run_config.json'
    run_id = uuid4().hex
    if snapshot_path.exists():
        snapshot = json.loads(snapshot_path.read_text(encoding='utf-8'))
        if snapshot.get('run_fp') != run_fp:
            raise ValueError('Output đã có run khác cấu hình/pool/dữ liệu; chọn --output-dir mới.')
        run_id = snapshot['run_id']
    elif any((out_dir / name).exists() for name in ('best_prompt.json', 'candidate_scores.json')):
        raise ValueError('Output cũ thiếu run_config.json; chọn --output-dir mới.')
    write_json(snapshot_path, {
        'run_id': run_id, 'run_fp': run_fp,
        'config': {**cfg, 'target_llm': target_cfg},
    })
    target = TargetLLM(target_cfg, str(cache_dir))
    metric = make_fitness_evaluator(cfg['fitness'], str(cache_dir), data=data)
    refs = [s.reference for s in samples]
    scores = []
    for index, prompt in enumerate(prompts, 1):
        progress = f'[RS {index}/{len(prompts)}]'
        metrics = evaluate_prompt(prompt, target, metric, samples, refs, validation_samples, progress)
        scores.append({'candidate_id': index, 'prompt': prompt, **metrics})
        write_json(out_dir / 'candidate_scores.json', {
            'run_id': run_id, 'run_fp': run_fp, 'selection_split': split,
            'num_samples': len(samples), 'num_candidates': len(prompts), 'candidates': scores,
        })
    # Hòa điểm: giữ prompt xuất hiện trước trong file.
    best = max(scores, key=lambda row: row['fitness'])
    result = {
        'run_id': run_id, 'run_fp': run_fp, 'method': 'random_search_best_of_n',
        'best_prompt': best['prompt'], 'best_fitness': best['fitness'],
        'selection_split': split, 'num_samples': len(samples), 'num_candidates': len(prompts),
    }
    write_json(out_dir / 'best_prompt.json', result)
    print(f"[RS] Đã chọn p*: fitness={best['fitness']:.4f}; {len(prompts)} prompt × {len(samples)} mẫu")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    parser.add_argument('--prompt-file', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--data-root', help='Thư mục Parquet local; mặc định tự dùng dữ liệu đã tải trong repo.')
    parser.add_argument('--val-num-samples', type=int, help='Ghi đè số mẫu validation trong config.')
    parser.add_argument('--stage', choices=('all', 'validation', 'test'), default='all')
    args = parser.parse_args()
    if args.val_num_samples is not None and args.val_num_samples < 1:
        parser.error('--val-num-samples phải dương.')

    from dotenv import load_dotenv
    load_dotenv(override=False)
    args.output_dir = args.output_dir or Path('runs') / (args.task or '') / 'random_search'
    if args.stage != 'test':
        from ..de.data import DEFAULT_DATASET_ID
        from ..de.run_de import set_seed
        cfg = load_config(args.config, task=args.task, method='random_search')
        if args.data_root:
            cfg['data']['dataset_dir'] = args.data_root
        elif not cfg['data'].get('dataset_dir') and cfg['data'].get('dataset_id', DEFAULT_DATASET_ID) == DEFAULT_DATASET_ID:
            local_data = Path('data/med_findings_gen/VNMedical_bv175')
            if any(local_data.glob('data/val-*.parquet')):
                cfg['data']['dataset_dir'] = str(local_data)
        if args.val_num_samples is not None:
            cfg['data']['num_samples'] = args.val_num_samples
        set_seed(int(cfg.get('seed', 5)))
        pool = args.prompt_file or cfg.get('prompt_pool', {}).get('gpt', 'data/med_findings_gen/prompts_auto.txt')
        select_prompt(cfg, Path(pool), args.output_dir)
    if args.stage != 'validation':
        # select_prompt đã kết thúc; nhả bộ nhớ validation trước khi nạp evaluator test.
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        from ..de.evaluate_de import evaluate
        evaluate(args.output_dir, args.config, args.data_root, None, task=args.task)


if __name__ == '__main__':
    main()
