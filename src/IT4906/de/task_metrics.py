"""Metrics for label prediction and multi-reference image captioning."""

from __future__ import annotations

import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .fitness import CachedFitness
from .progress import progress_stage
from .prompt_search import fingerprint


def _label_key(text: str) -> str:
    wrappers = " \t\n\r\"'`*_.![]()“”‘’"
    text = unicodedata.normalize("NFKC", text).casefold().strip(wrappers)
    text = re.sub(r"^(?:label|answer|sentiment|topic|category|classification)\s*:\s*", "", text)
    text = re.sub(r"\s*/\s*", "/", text)
    return " ".join(text.strip(wrappers).split())


class ClassificationFitness(CachedFitness):
    def __init__(self, labels: list[str], aliases: dict[str, str], cache_dir: str):
        self.labels = labels
        self.label_lookup = {_label_key(label): label for label in labels}
        if len(labels) < 2 or len(self.label_lookup) != len(labels) or set(aliases.values()) - set(labels):
            raise ValueError("Expected distinct class names and aliases mapped to those names.")
        self.label_lookup.update({_label_key(alias): label for alias, label in aliases.items()})
        super().__init__(cache_dir, fingerprint({"metric": "classification.v1", "labels": labels, "aliases": aliases}))

    def _score(self, cands: list[str], refs: list[str], progress: str) -> dict:
        if set(refs) - set(self.labels):
            raise ValueError("References must be canonical class names.")
        predictions = [self.label_lookup.get(_label_key(text)) for text in cands]
        ref_counts = Counter(refs)
        pred_counts = Counter(predictions)
        print(f"{progress} nhãn hợp lệ={len(refs) - pred_counts[None]}/{len(refs)}", flush=True)
        hits = Counter(ref for pred, ref in zip(predictions, refs, strict=True) if pred == ref)
        accuracy = sum(hits.values()) / len(refs)
        totals = [2 * hits[label] / (ref_counts[label] + pred_counts[label])
                  for label in self.labels if ref_counts[label] + pred_counts[label]]
        return {"accuracy": accuracy, "macro_f1": sum(totals) / len(self.labels), "fitness": accuracy}


def _meteor_score(refs: dict[int, list[str]], predictions: dict[int, list[str]]) -> float:
    from pycocoevalcap.meteor import meteor

    jar = Path(meteor.__file__).with_name(meteor.METEOR_JAR).resolve()
    reference_count = max(map(len, refs.values()))
    # METEOR's plaintext input expects the same number of references for each image.
    # Repeating a reference leaves the best-reference alignment unchanged.
    with TemporaryDirectory() as tmp:
        hypotheses = Path(tmp) / "hypotheses.txt"
        references = Path(tmp) / "references.txt"
        hypotheses.write_text("".join(predictions[i][0] + "\n" for i in refs), encoding="utf-8")
        references.write_text("".join(
            caption + "\n" for group in refs.values()
            for caption in group + [group[-1]] * (reference_count - len(group))
        ), encoding="utf-8")
        result = subprocess.run(
            ["java", "-Xmx2G", "-jar", str(jar), str(hypotheses), str(references),
             "-l", "en", "-norm", "-r", str(reference_count)],
            cwd=tmp, capture_output=True, text=True, encoding="utf-8", timeout=600,
        )
    match = re.search(r"^Final score:\s+(\S+)", result.stdout, re.MULTILINE)
    if result.returncode or match is None:
        raise RuntimeError(f"METEOR failed: {result.stderr.strip() or result.stdout[-500:].strip()}")
    return float(match[1])


class CaptionFitness(CachedFitness):
    def __init__(self, cache_dir: str, *, test: bool):
        stage = "test" if test else "dev"
        super().__init__(cache_dir, f"captioning.v1.{stage}")
        self.test = test
        self._references = None
        self._tokenized_refs = None

    @staticmethod
    def _tokenize(captions: list[list[str]]) -> dict[int, list[str]]:
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

        # Keep a line for each empty model output; PTB removes the period as punctuation.
        items = {i: [{"caption": " ".join(text.split()) or "."} for text in group]
                 for i, group in enumerate(captions)}
        tokenized = PTBTokenizer().tokenize(items)
        if tokenized.keys() != items.keys() or any(len(tokenized[i]) != len(group) for i, group in items.items()):
            raise RuntimeError("PTBTokenizer did not return all captions. Check the Java installation.")
        return tokenized

    def _score(self, cands: list[str], refs: list[list[str]], progress: str) -> dict:
        from pycocoevalcap.cider.cider import Cider

        with progress_stage(f"{progress} tính CIDEr trên {len(cands)} ảnh"):
            if self._references != refs:
                self._tokenized_refs = self._tokenize(refs)
                self._references = refs
            predictions = self._tokenize([[text] for text in cands])
            cider = float(Cider().compute_score(self._tokenized_refs, predictions)[0])
        scores = {"cider": cider, "fitness": cider}
        if self.test:
            from pycocoevalcap.bleu.bleu import Bleu
            from pycocoevalcap.rouge.rouge import Rouge

            with progress_stage(f"{progress} tính BLEU-4, METEOR, ROUGE-L"):
                bleu, _ = Bleu(4).compute_score(self._tokenized_refs, predictions, verbose=0)
                scores.update(bleu4=float(bleu[3]), meteor=_meteor_score(self._tokenized_refs, predictions),
                              rougeL=float(Rouge().compute_score(self._tokenized_refs, predictions)[0]))
        return scores
