"""Load ordered task examples and render candidate instructions with their inputs."""

from __future__ import annotations

import glob
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from PIL import Image

DEFAULT_DATASET_ID = "MilitaryHospital175/VNMedical_bv175"

# Prompt hệ thống theo Appendix A (paper ViX-Ray)
SYSTEM_PROMPT = "Bạn là trợ lý bác sĩ"

# Câu hỏi mặc định theo format Stage 1 của paper (dùng khi prompt không chứa placeholder)
DEFAULT_TASK_QUESTION = "Cho biết bệnh nhân bị gì?"

# Mapping placeholder trong prompt mẫu -> tên cột dataset.
# ⚠️ Prompt mẫu ghi "Kĩ thuật" (kẻ-short i) trong khi cột dataset là "Kỹ thuật".
PLACEHOLDER_ALIASES = {
    "Ages": "Ages",
    "sex": "sex",
    "View": "view",
    "Ghi chú": "Ghi chú",
    "Kĩ thuật": "Kỹ thuật",  # placeholder -> cột
    "Kỹ thuật": "Kỹ thuật",
}
_PLACEHOLDER_RE = re.compile(r"\{(" + "|".join(map(re.escape, PLACEHOLDER_ALIASES)) + r")\}")

# Đổi khi cách render prompt thay đổi kết quả: được đưa vào key cache fitness và
# fingerprint checkpoint để không tái dùng điểm chấm trên prompt render kiểu cũ.
# v2 (2026-11-21): {View}/{Kĩ thuật} trước đây không được thay vì render_prompt
# format_map thẳng theo tên cột (view, Kỹ thuật) thay vì qua PLACEHOLDER_ALIASES.
PROMPT_RENDER_VERSION = "placeholder-alias.v2"


@dataclass
class Sample:
    idx: int
    meta: dict[str, Any]  # Ages, sex, view, Ghi chú, Kỹ thuật
    image: Image.Image | None
    findings_gt: str  # Legacy field name used by medical notebook callers.
    text: str | None = None

    @property
    def reference(self) -> str:
        return self.findings_gt

    def identity(self) -> tuple:
        return (self.idx, self.meta if self.text is None else self.text, self.reference)

    def close_image(self) -> None:
        if self.image is not None:
            self.image.close()


def find_parquet_files(dataset_dir: str, split: str) -> list[str]:
    """Tìm các shard parquet của một split, sắp theo tên tăng dần.

    dataset_dir có thể là HF snapshot (parquet nằm ở <dir>/data/) hoặc thư mục phẳng
    (Kaggle dataset). Thứ tự file + thứ tự dòng trong file = "thứ tự gốc" của split
    (cần xác nhận lại với nhóm — item mở trong TODO).
    """
    candidates = [
        os.path.join(dataset_dir, "data", f"{split}-*.parquet"),
        os.path.join(dataset_dir, f"{split}-*.parquet"),
        os.path.join(dataset_dir, split, "*.parquet"),
        os.path.join(dataset_dir, f"{split}.parquet"),
        os.path.join(dataset_dir, "data", f"{split}.parquet"),
    ]
    for pattern in candidates:
        files = sorted(glob.glob(pattern))
        if files:
            return files
    raise FileNotFoundError(
        f"Không tìm thấy parquet cho split '{split}' trong '{dataset_dir}'. "
        f"Đã thử: {candidates}"
    )


def iter_split(
    dataset_dir: str | None,
    split: str,
    num_samples: int | None = None,
    *,
    dataset_id: str = DEFAULT_DATASET_ID,
    input_column: str | None = None,
    reference_column: str | None = None,
) -> Iterator[Sample]:
    """Đọc lần lượt các mẫu từ Parquet local hoặc stream từ Hugging Face."""
    from datasets import load_dataset

    if bool(input_column) != bool(reference_column):
        raise ValueError("Text tasks require both data.input_column and data.reference_column.")
    if dataset_dir:
        csv_file = Path(dataset_dir) / f"{split}.csv"
        if csv_file.is_file():
            rows = load_dataset("csv", data_files={split: str(csv_file)}, split=split)
        else:
            files = find_parquet_files(dataset_dir, split)
            rows = load_dataset("parquet", data_files={split: files}, split=split)
    else:
        rows = load_dataset(dataset_id, split=split, streaming=True)
    for i, row in enumerate(islice(rows, num_samples)):
        if input_column:
            value, reference = row[input_column], row[reference_column]
            if not isinstance(value, str) or not isinstance(reference, str):
                raise ValueError(f"Missing text or reference at {split}[{i}] in {dataset_dir or dataset_id}")
            yield Sample(i, {}, None, reference.strip(), text=value.strip())
            continue
        meta = {
            "Ages": str(row["Ages"]),
            "sex": str(row["sex"]),
            "view": str(row["view"]),
            "Ghi chú": str(row["Ghi chú"]),
            "Kỹ thuật": str(row["Kỹ thuật"]),
        }
        yield Sample(
            idx=i,
            meta=meta,
            image=row["image"],
            findings_gt=str(row["findings"]).strip(),
        )


def task_samples(data: dict, split: str, limit: int | None) -> Iterator[Sample]:
    return iter_split(data.get("dataset_dir"), split, limit,
                      dataset_id=data.get("dataset_id", DEFAULT_DATASET_ID),
                      input_column=data.get("input_column"), reference_column=data.get("reference_column"))


def load_split(
    dataset_dir: str | None,
    split: str,
    num_samples: int | None = None,
    *,
    dataset_id: str = DEFAULT_DATASET_ID,
) -> list[Sample]:
    return list(iter_split(dataset_dir, split, num_samples, dataset_id=dataset_id))


def render_prompt(template: str, sample: Sample, append_metadata: bool = True) -> str:
    """Render prompt evolve + metadata của sample.

    - Nếu template chứa placeholder {Ages} {sex} {View} {Ghi chú} {Kĩ thuật} -> substitute
      qua PLACEHOLDER_ALIASES (ngoặc nhọn khác giữ nguyên văn).
    - Nếu template KHÔNG chứa placeholder nào -> nối thêm dòng metadata + câu hỏi
      theo format Stage 1 của paper ViX-Ray.
    """
    if sample.text is not None:
        return f"{template.strip()}\n\n{sample.text}"
    meta = dict(sample.meta)
    if _PLACEHOLDER_RE.search(template):
        return substitute_placeholders(template, meta).strip()
    rendered = template.strip()
    if append_metadata:
        meta_line = (
            f"Thông tin bệnh nhân: {meta['sex']}, {meta['Ages']} tuổi. "
            f"Chụp X-quang {meta['view']} ({meta['Kỹ thuật']}; {meta['Ghi chú']})."
        )
        rendered = f"{rendered}\n\n{meta_line}\n\n{DEFAULT_TASK_QUESTION}"
    return rendered.strip()


def substitute_placeholders(template: str, meta: dict[str, Any]) -> str:
    """Substitute placeholder theo alias ('View' -> cột view, 'Kĩ thuật' -> cột 'Kỹ thuật').

    Chỉ thay các placeholder đã biết; ngoặc nhọn khác (VD prompt tiến hóa chứa JSON)
    giữ nguyên văn thay vì làm format_map lỗi. Placeholder thiếu cột giữ nguyên.
    """
    def repl(match: re.Match) -> str:
        column = PLACEHOLDER_ALIASES[match.group(1)]
        return str(meta[column]) if column in meta else match.group(0)

    return _PLACEHOLDER_RE.sub(repl, template)
