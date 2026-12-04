"""Dispatch task metrics and cache prompt fitness."""

from __future__ import annotations

import hashlib
import json
import shutil
from importlib import import_module
from pathlib import Path

from .artifacts import write_json
from .data import PROMPT_RENDER_VERSION
from .progress import progress_stage


def check_metric_dependencies(cfg: dict | None = None, *, include_bleu: bool = False) -> None:
    """Kiểm tra thư viện tính điểm trước khi nạp Target LLM."""
    kind = (cfg or {}).get("kind", "generation")
    modules = []
    if kind == "generation":
        modules.extend([("bert_score", "bert-score"), ("rouge_score.rouge_scorer", "rouge-score")])
    elif kind == "captioning":
        modules.append(("pycocoevalcap.cider.cider", "pycocoevalcap"))
        if shutil.which("java") is None:
            raise RuntimeError("Cần Java trên PATH để chấm caption bằng pycocoevalcap.")
    if include_bleu:
        modules.append(("sacrebleu.metrics", "sacrebleu"))

    missing = []
    for module, package in modules:
        try:
            import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name != module.split(".", 1)[0]:
                raise
            missing.append(package)

    if missing:
        raise ModuleNotFoundError(
            f"Thiếu thư viện tính điểm: {', '.join(missing)}. "
            "Chạy `bash deployment/kaggle/run.sh --mode setup` với cùng PYTHON_BIN rồi thử lại."
        )


def _metric_fingerprint(cfg: dict) -> str:
    payload = json.dumps(
        {
            "bertscore_model": cfg.get("bertscore_model"),
            "bertscore_lang": cfg.get("bertscore_lang"),
            **({"rouge_types": cfg["rouge_types"]} if "rouge_types" in cfg else {}),
            "rouge_type": cfg.get("rouge_type", "rougeL"),
            "use_stemmer": bool(cfg.get("rouge_use_stemmer", False)),
            "w_bertscore": cfg.get("weight_bertscore", 0.7),
            "w_rouge": cfg.get("weight_rouge", 0.3),
            "zero_empty_predictions": cfg.get("zero_empty_predictions", False),
            "bertscore_bf16": bool(cfg.get("bertscore_bf16", False)),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]


class CachedFitness:
    def __init__(self, cache_dir: str, fingerprint: str):
        self.cache_path = Path(cache_dir) / f"fitness_cache_{fingerprint}.json"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, dict] = {}
        if self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    def score(self, prompt_text: str, cands: list[str], refs: list, *, progress: str = "[fitness]") -> dict:
        if not refs or len(cands) != len(refs):
            raise ValueError("Expected matching, nonempty prediction and reference lists.")
        inputs = [PROMPT_RENDER_VERSION, prompt_text, cands, refs]
        key = hashlib.sha1(json.dumps(inputs, ensure_ascii=False).encode("utf-8")).hexdigest()
        if key in self.cache:
            print(f"{progress} dùng fitness đã lưu cho {len(refs)} mẫu", flush=True)
            return self.cache[key]
        scores = self._score(cands, refs, progress)
        self.cache[key] = scores
        write_json(self.cache_path, self.cache)
        print(f"{progress} " + " ".join(f"{name}={value:.4f}" for name, value in scores.items()), flush=True)
        return scores


class FitnessEvaluator(CachedFitness):
    def __init__(self, cfg: dict, cache_dir: str):
        from rouge_score import rouge_scorer

        fingerprint = _metric_fingerprint(cfg)
        super().__init__(cache_dir, fingerprint)
        self.bertscore_model: str = cfg["bertscore_model"]
        self.bertscore_lang: str | None = cfg.get("bertscore_lang")
        self.rouge_types = cfg.get("rouge_types", [cfg.get("rouge_type", "rougeL")])
        if not self.rouge_types or len(set(self.rouge_types)) != len(self.rouge_types):
            raise ValueError("fitness.rouge_types must contain distinct ROUGE metrics.")
        self.use_stemmer: bool = bool(cfg.get("rouge_use_stemmer", False))
        self.w_bertscore: float = float(cfg.get("weight_bertscore", 0.7))
        self.w_rouge: float = float(cfg.get("weight_rouge", 0.3))
        self.zero_empty_predictions = cfg.get("zero_empty_predictions", False)
        self.batch_size: int = int(cfg.get("batch_size", 32))
        self.bertscore_bf16: bool = bool(cfg.get("bertscore_bf16", False))
        self.device_cfg: str | None = cfg.get("device")  # VD "cuda:1"; None = tự chọn
        self._bertscore = None  # lazy: nạp khi lần đầu tính
        self._rouge = rouge_scorer.RougeScorer(self.rouge_types, use_stemmer=self.use_stemmer)
        self.fp = fingerprint

    def _ensure_bertscore(self, progress: str):
        if self._bertscore is None:
            import torch
            from bert_score import BERTScorer

            kwargs: dict = {"model_type": self.bertscore_model, "batch_size": self.batch_size}
            if self.bertscore_lang:
                kwargs["lang"] = self.bertscore_lang
            device = self.device_cfg or self._auto_device()
            try:
                with progress_stage(f"{progress} nạp BERTScore {self.bertscore_model} trên {device}"):
                    self._bertscore = BERTScorer(**kwargs, device=device)
                    if device != "cpu" and self.bertscore_bf16:
                        self._bertscore._model.to(torch.bfloat16)
            except torch.OutOfMemoryError:
                print(
                    f"[fitness] OOM trên {device} → BERTScore chuyển sang CPU "
                    "(chậm hơn nhưng vẫn chạy)"
                )
                with progress_stage(f"{progress} nạp BERTScore {self.bertscore_model} trên CPU"):
                    self._bertscore = BERTScorer(**kwargs, device="cpu")
        return self._bertscore

    @staticmethod
    def _auto_device() -> str:
        """GPU0 thường đã chứa target LLM + một phần evolution model → ưu tiên GPU1."""
        import torch

        n = torch.cuda.device_count()
        if n >= 2:
            return "cuda:1"
        return "cuda" if n == 1 else "cpu"

    def _score(self, cands: list[str], refs: list[str], progress: str) -> dict:
        count = len(refs)
        if self.zero_empty_predictions:
            valid = [(c, r) for c, r in zip(cands, refs, strict=True) if c.strip() and r.strip()]
            cands = [c for c, _ in valid]
            refs = [r for _, r in valid]
        else:
            # Historical medical runs scored empty strings using this placeholder.
            cands = [c if c and c.strip() else "(trống)" for c in cands]
            refs = [r if r and r.strip() else "(trống)" for r in refs]
        bertscore_f1 = 0.0
        if cands:
            bert = self._ensure_bertscore(progress)
            with progress_stage(f"{progress} tính BERTScore F1 trên {len(cands)} mẫu"):
                _, _, bf1 = bert.score(cands, refs)
                bertscore_f1 = float(bf1.mean().item()) * (len(cands) / count)
        with progress_stage(f"{progress} tính {', '.join(self.rouge_types)} F1 trên {len(cands)} mẫu"):
            totals = dict.fromkeys(self.rouge_types, 0.0)
            for cand, ref in zip(cands, refs, strict=True):
                for name, score in self._rouge.score(ref, cand).items():
                    totals[name] += score.fmeasure
            rouge = {f"{name}_f1": total / count for name, total in totals.items()}
        mean_rouge = sum(rouge.values()) / len(rouge)
        fitness = self.w_bertscore * bertscore_f1 + self.w_rouge * mean_rouge
        return {"bertscore_f1": bertscore_f1, **rouge, "fitness": fitness}


def make_fitness_evaluator(cfg: dict, cache_dir: str, *, data: dict, test: bool = False) -> CachedFitness:
    kind = cfg.get("kind", "generation")
    if kind == "generation":
        return FitnessEvaluator(cfg, cache_dir)
    from .task_metrics import CaptionFitness, ClassificationFitness

    if kind == "classification":
        return ClassificationFitness(data["label_names"], cfg.get("label_aliases", {}), cache_dir)
    if kind == "captioning":
        return CaptionFitness(cache_dir, test=test)
    raise ValueError(f"Unknown fitness.kind: {kind!r}")
