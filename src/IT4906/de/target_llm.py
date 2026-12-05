"""Generate task outputs from text or image-text inputs using a local model or an API."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from time import monotonic

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

from ..config import DEFAULT_TARGET_MODELS
from .cuda_compat import apply_turing_sdpa_patch, warm_up_cuda_triangular_solve
from .data import SYSTEM_PROMPT, Sample
from .progress import dump_thread_stacks_after, progress_stage


def resolve_target_config(cfg: dict, evolution_cfg: dict | None = None) -> dict:
    """Điền model mặc định và ghi nhận endpoint mà không lưu thông tin xác thực."""
    result = cfg.copy()
    provider = cfg.get("provider", "local")  # Config và snapshot cũ đều dùng local.
    if provider not in DEFAULT_TARGET_MODELS:
        raise ValueError(f"Provider Target LLM không hợp lệ: {provider}")
    result["provider"] = provider
    model_ids = result.pop("models", {})
    result["model_id"] = cfg.get("model_id") or model_ids.get(provider) or DEFAULT_TARGET_MODELS[provider]
    if provider == "openai":
        if "chat_template_kwargs" in cfg:
            result["extra_body"] = {**(cfg.get("extra_body") or {}), "chat_template_kwargs": cfg["chat_template_kwargs"]}
        evolution_cfg = evolution_cfg or {}
        for field, default in (
            ("base_url_env", "EVOLUTION_LLM_BASE_URL"),
            ("api_key_env", "EVOLUTION_LLM_API_KEY"),
        ):
            result[field] = cfg.get(field) or evolution_cfg.get(field, default)
            if not os.environ.get(result[field]):
                raise RuntimeError(f"Target LLM qua OpenAI-compatible API cần biến {result[field]}.")
        base_url = os.environ[result["base_url_env"]].rstrip("/")
        result["endpoint_fingerprint"] = hashlib.sha256(base_url.encode("utf-8")).hexdigest()
    return result


def target_result_config(cfg: dict) -> dict:
    """Phần cấu hình ảnh hưởng đến kết quả sinh và cache."""
    if cfg.get("provider") == "openai":
        return {
            **{k: cfg[k] for k in ("system_prompt", "input_modality", "output_instruction") if k in cfg},
            "provider": "openai",
            "model_id": cfg["model_id"],
            "endpoint_fingerprint": cfg["endpoint_fingerprint"],
            "max_new_tokens": int(cfg.get("max_new_tokens", 128)),
            "do_sample": bool(cfg.get("do_sample", False)),
            "extra_body": cfg.get("extra_body") or {},
        }
    result = cfg.copy()
    for field in ("provider", "base_url_env", "api_key_env", "endpoint_fingerprint", "api_concurrency", "extra_body"):
        result.pop(field, None)
    if not result.get("do_sample", False) or int(result.get("num_gpus", 1)) == 1:
        result.pop("num_gpus", None)
    return result


def _key(gen_fp: str, prompt_text: str, sample_idx: int) -> str:
    raw = f"{gen_fp}||{prompt_text}||{sample_idx}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


class TargetLLM:
    def __init__(self, cfg: dict, cache_dir: str):
        cfg = resolve_target_config(cfg)
        self.provider: str = cfg["provider"]
        self._trace = self.provider == "local" and os.environ.get("IT4906_TARGET_TRACE") == "1"
        self.model_id: str = cfg["model_id"]
        self.input_modality = cfg.get("input_modality")
        self.text_only = self.input_modality == "text"
        self.system_prompt = cfg.get("system_prompt", None if self.text_only else SYSTEM_PROMPT)
        self.output_instruction = cfg.get("output_instruction")
        self.chat_template_kwargs = cfg.get("chat_template_kwargs", {})
        self.max_new_tokens: int = int(cfg.get("max_new_tokens", 128))
        self.do_sample: bool = bool(cfg.get("do_sample", False))  # greedy mặc định cho eval
        if self.provider == "openai":
            self.batch_size = 1  # One input per chat completion.
            self._workers = int(cfg.get("api_concurrency", 2))
            if self._workers < 1:
                raise ValueError("target_llm.api_concurrency phải lớn hơn 0.")
            self._extra_body = cfg.get("extra_body") or {}
            generation_cfg = target_result_config(cfg)
        else:
            self.batch_size = int(cfg.get("batch_size", 16))
            self._workers = int(cfg.get("num_gpus", 1))
            if self._workers not in (1, 2):
                raise ValueError("target_llm.num_gpus phải là 1 hoặc 2.")
            self._use_cuda = torch.cuda.is_available()
            if self._workers == 2 and (not self._use_cuda or torch.cuda.device_count() < 2):
                raise ValueError("--target-gpus 2 cần hai GPU CUDA khả dụng.")
            dtype = cfg.get("dtype", "bfloat16")
            self.dtype = getattr(torch, dtype)
            generation_cfg = {
                "model_id": self.model_id,
                "dtype": dtype,
                "do_sample": self.do_sample,
                "max_new_tokens": self.max_new_tokens,
                "num_gpus": self._workers,
            }
            for key in ("system_prompt", "chat_template_kwargs", "input_modality", "output_instruction"):
                if key in cfg:
                    generation_cfg[key] = cfg[key]
            generation_cfg = target_result_config(generation_cfg)
        self._gen_fp = hashlib.sha1(
            json.dumps(generation_cfg, sort_keys=True).encode("utf-8")
        ).hexdigest()[:10]
        self.cache_path = Path(cache_dir) / f"gen_cache_{self._gen_fp}.jsonl"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, str] = {}
        if self.cache_path.exists():
            with self.cache_path.open("r+b") as f:
                while line := f.readline():
                    if not line.endswith(b"\n"):
                        # Tiến trình trước có thể bị ngắt khi đang ghi dòng cuối.
                        f.truncate(f.tell() - len(line))
                        break
                    if line.strip():
                        rec = json.loads(line)
                        self.cache[rec["k"]] = rec["v"]
        if self.provider == "openai":
            from openai import OpenAI

            self._client = OpenAI(
                base_url=os.environ[cfg["base_url_env"]], api_key=os.environ[cfg["api_key_env"]], timeout=120.0
            )
            print(f"[target] provider=openai model={self.model_id} concurrency={self._workers}", flush=True)
        else:
            self._load_local()

    @property
    def parallel_batch_size(self) -> int:
        return self.batch_size * self._workers

    def _load_local(self) -> None:
        apply_turing_sdpa_patch()
        model_config = AutoConfig.from_pretrained(self.model_id)
        if self._use_cuda and self._workers > 1 and model_config.model_type in ("qwen3_5", "qwen3_5_moe"):
            with progress_stage("[target] khởi tạo CUDA triangular solve"):
                warm_up_cuda_triangular_solve()
        has_vision = getattr(model_config, "vision_config", None) is not None
        model_cls = AutoModelForImageTextToText if has_vision else AutoModelForCausalLM
        processor_cls = AutoProcessor if has_vision and not self.text_only else AutoTokenizer
        self._replicas = []
        for gpu in range(self._workers):
            placement = f"cuda:{gpu}" if self._use_cuda else "auto"
            with progress_stage(f"[target] nạp {self.model_id} trên {placement}"):
                processor = processor_cls.from_pretrained(self.model_id)
                tokenizer = getattr(processor, "tokenizer", processor)
                tokenizer.padding_side = "left"
                if tokenizer.pad_token_id is None:
                    tokenizer.pad_token = tokenizer.eos_token
                model = model_cls.from_pretrained(
                    self.model_id, dtype=self.dtype, device_map={"": gpu} if self._use_cuda else "auto"
                )
                model.eval()
                self._replicas.append((processor, model))

    def generate(self, prompt_text: str, sample: Sample) -> str:
        """Generate one output, reusing cached predictions."""
        return self.generate_batch([(prompt_text, sample)])[0]

    def generate_batch(self, pairs: list[tuple[str, Sample]], *, progress: str | None = None) -> list[str]:
        """Generate outputs in input order, reusing cached predictions."""
        todo = [(p, s) for p, s in pairs if _key(self._gen_fp, p, s.idx) not in self.cache]
        cached = len(pairs) - len(todo)
        if progress and not todo:
            print(f"{progress} Output dùng cache {cached}/{len(pairs)} mẫu", flush=True)
        backend = (
            f"API, {self._workers} request song song" if self.provider == "openai" else f"{self._workers} bản model"
        )
        stage = (
            progress_stage(f"{progress} sinh output cho {len(todo)} mẫu với {backend}, "
                           f"cache ban đầu {cached}/{len(pairs)}")
            if progress and todo else nullcontext()
        )
        watchdog = dump_thread_stacks_after(60) if self._trace and todo else nullcontext()
        with stage, watchdog:
            generated = 0
            for batch_no, (chunk, outs) in enumerate(self._generate_missing(todo), start=1):
                if self._trace:
                    print(f"[target trace] ghi cache batch {batch_no} ({len(chunk)} mẫu)", flush=True)
                self._append_cache(
                    [(_key(self._gen_fp, p, s.idx), o) for (p, s), o in zip(chunk, outs, strict=True)]
                )
                generated += len(chunk)
                if self._trace or (progress and (batch_no == 1 or batch_no % 10 == 0 or generated == len(todo))):
                    print(f"{progress or '[target trace]'} Output {cached + generated}/{len(pairs)} mẫu", flush=True)
        # gộp kết quả theo thứ tự yêu cầu
        return [self.cache[_key(self._gen_fp, p, s.idx)] for p, s in pairs]

    def _generate_missing(
        self, pairs: list[tuple[str, Sample]]
    ) -> Iterator[tuple[list[tuple[str, Sample]], list[str]]]:
        chunks = [pairs[i : i + self.batch_size] for i in range(0, len(pairs), self.batch_size)]
        if self._workers == 1 or len(chunks) <= 1:
            for chunk in chunks:
                yield chunk, self._generate_batch(chunk)
            return

        with ThreadPoolExecutor(max_workers=self._workers) as executor:
            for i in range(0, len(chunks), self._workers):
                pending = {
                    executor.submit(self._generate_batch, chunk, replica_index): chunk
                    for replica_index, chunk in enumerate(chunks[i : i + self._workers])
                }
                error = None
                for future in as_completed(pending):
                    try:
                        results = future.result()
                    except Exception as exc:
                        if error is None:
                            error = exc
                    else:
                        yield pending[future], results
                if error is not None:
                    raise error

    def _generate_batch(self, pairs: list[tuple[str, Sample]], replica_index: int = 0) -> list[str]:
        if self.provider == "openai":
            return [self._generate_api(prompt, sample) for prompt, sample in pairs]
        return self._generate_local_batch(pairs, replica_index)

    def _messages(self, prompt: str, sample: Sample, *, for_api: bool) -> list[dict]:
        messages = []
        if self.system_prompt:
            system = self.system_prompt if for_api else [{"type": "text", "text": self.system_prompt}]
            messages.append({"role": "system", "content": system})
        if self.output_instruction:
            prompt = f"{prompt}\n\n{self.output_instruction}"
        content = prompt
        if sample.image is not None:
            if for_api:
                with BytesIO() as buffer:
                    sample.image.convert("RGB").save(buffer, format="PNG")
                    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
                attachment = {"type": "image_url", "image_url": {"url": url}}
            else:
                attachment = {"type": "image", "image": sample.image}
            content = [{"type": "text", "text": prompt}, attachment]
        messages.append({"role": "user", "content": content})
        return messages

    def _generate_api(self, prompt_text: str, sample: Sample) -> str:
        from openai import APIError

        messages = self._messages(prompt_text, sample, for_api=True)
        options = {"top_p": 0.95} if self.do_sample else {}
        if self._extra_body:
            options["extra_body"] = self._extra_body
        error_context = f"Target LLM API (model={self.model_id}, sample={sample.idx})"
        try:
            response = self._client.chat.completions.create(
                model=self.model_id, messages=messages, max_tokens=self.max_new_tokens,
                temperature=1.0 if self.do_sample else 0.0, **options,
            )
        except APIError as exc:
            raise RuntimeError(f"{error_context}: {exc}") from exc
        if not response.choices:
            raise RuntimeError(f"{error_context}: phản hồi thiếu choices.")
        choice = response.choices[0]
        text = (choice.message.content or "").strip()
        if not text and choice.finish_reason == "length":
            raise RuntimeError(f"{error_context}: hết max_tokens trước khi sinh output.")
        return text

    @torch.inference_mode()
    def _generate_local_batch(self, pairs: list[tuple[str, Sample]], replica_index: int) -> list[str]:
        processor, model = self._replicas[replica_index]
        start = monotonic()
        if self._trace:
            ids = ",".join(str(sample.idx) for _, sample in pairs)
            label = f"[target trace] {model.device} mẫu=[{ids}]"
            print(f"{label} · tokenize", flush=True)
        conversations = [self._messages(prompt, sample, for_api=False) for prompt, sample in pairs]
        prompts_text = processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False, **self.chat_template_kwargs
        )
        image_args = {}
        if pairs[0][1].image is not None:
            image_args["images"] = [[s.image] for _, s in pairs]
        inputs = processor(text=prompts_text, padding=True, return_tensors="pt", **image_args)
        gen_kwargs: dict = dict(max_new_tokens=self.max_new_tokens)
        if not image_args or self.input_modality == "image":
            gen_kwargs["do_sample"] = self.do_sample
        if self.do_sample:
            gen_kwargs.update(do_sample=True, top_k=0, top_p=0.95)
        with torch.cuda.device(replica_index) if self._use_cuda else nullcontext():
            if self._trace:
                print(f"{label} · chuyển input {tuple(inputs['input_ids'].shape)} lên {model.device}", flush=True)
            inputs = inputs.to(model.device)
            if self._trace:
                print(f"{label} · model.generate bắt đầu", flush=True)
            output = model.generate(**inputs, **gen_kwargs)
            if self._trace:
                print(f"{label} · model.generate xong, bắt đầu decode", flush=True)
            trimmed = output[:, inputs["input_ids"].shape[1]:]
            decoded = processor.batch_decode(trimmed, skip_special_tokens=True)
        if self._trace:
            print(f"{label} · decode xong ({monotonic() - start:.1f}s)", flush=True)
        return [d.strip() for d in decoded]

    def _append_cache(self, records: list[tuple[str, str]]) -> None:
        for k, v in records:
            self.cache[k] = v
        with open(self.cache_path, "a", encoding="utf-8") as f:
            for k, v in records:
                f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")
