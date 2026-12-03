# HANDOVER — Pipeline DE (EvoPrompt) Medical Findings Generation

> Tài liệu bàn giao cho người tiếp nhận chạy full run. Cập nhật: **2026-11-14**.
> Đặc tả chi tiết module: `README.md` (cùng thư mục).
> ⚠️ Mọi lệnh bên dưới chạy **từ root repo** (thư mục chứa `configs/`, `pyproject.toml`).

## 1. Dự án là gì

Tối ưu prompt tạo phần **Findings** trong báo cáo X-quang ngực tiếng Việt bằng
**Differential Evolution + LLM** (thuật toán EvoPrompt):

- **Target LLM** — mặc định `Qwen3.5-9B` qua API OpenAI-compatible. Dùng `--target-provider local` để chạy `google/medgemma-1.5-4b-it` trên máy.
- **Fitness** — `0.7 × BERTScore(xlm-roberta-large) + 0.3 × ROUGE-L(F1)` so với findings thật, trên 200 sample đầu của split `val` (VNMedical_bv175).
- **Evolution LLM** — model lớn lai ghép + đột biến prompt theo instruction 4 bước EvoPrompt. Xem các provider ở §4.

## 2. Trạng thái hiện tại

| Hạng mục | Trạng thái |
|---|---|
| Code pipeline DE end-to-end | ✅ Xong, đã push nhánh `feat/de-med-findings` |
| Chạy thật kiểm chứng (đợt ngắn, Kaggle 2×T4, 11–12/11) | ✅ Đã xác nhận các fix (fp16 NaN, OOM, offspring rác, cache poison) |
| **Full run** (10 thế hệ × population 10 × 200 sample) | ❌ **Chưa chạy** — hết quota Kaggle 30h/tuần của người viết |

## 3. Cài đặt

```bash
git clone git@github.com:vohuutridung/IT4906.git && cd IT4906
git checkout feat/de-med-findings
uv sync                     # deps trong pyproject + tự cài package (editable)

# Deps nặng CHƯA đưa vào pyproject (file dùng chung với nhóm GA — chờ xác nhận).
# Cài riêng trên MÁY CHẠY (local/dev100/Kaggle):
uv pip install torch transformers accelerate bitsandbytes datasets pillow bert_score rouge-score sacrebleu pyyaml

# Credential cho Target LLM và Evolution LLM qua API:
cp .env.example .env        # rồi điền giá trị thật vào 2 biến (xem §4)

# Tải dataset (parquet lớn, ngoài git):
uv run python data/med_findings_gen/download_data.py
```

`.env` đã git-ignore — không bao giờ commit. Biến môi trường export thủ công cũng được
nhận (file `.env` chỉ được nạp nếu có, không ghi đè biến có sẵn).

## 4. Chọn provider cho Evolution LLM (`configs/de.yaml` → `evolution_llm.provider`)

| | `openai` (mặc định) | `openrouter` | `local` |
|---|---|---|---|
| Cách gọi | Một lượt qua endpoint OpenAI-compatible của nhóm | Một lượt qua OpenRouter với reasoning | Transformers load `medgemma-27b-text-it` 4-bit |
| Credential | `EVOLUTION_LLM_BASE_URL`, `EVOLUTION_LLM_API_KEY` | `OPENROUTER_API_KEY` | `HF_TOKEN` để tải model nếu cần |
| Model mặc định | `google/medgemma-27b-text-it` | `openai/gpt-oss-20b` | `google/medgemma-27b-text-it` |
| Yêu cầu GPU cho Evolution LLM | Chạy trên endpoint | Chạy trên OpenRouter | 27B 4-bit, dùng Kaggle **2×T4** hoặc 1 GPU ≥24GB |

Chọn bằng `--evolution-provider` và dùng `--evolution-model-id ID` nếu muốn đổi model cho lần chạy hiện tại. Hai cờ dùng được với CLI Python và script Kaggle. Với `openai`, ID là tên model trên endpoint. Với `local`, ID là tên repo Hugging Face.

Ở chế độ `openrouter`, runner bật reasoning và bóc tách prompt con từ `message.content` của cùng request. Runner thử gọi lại khi API báo lỗi.

## 5. Chạy

```bash
# 1) SMOKE TRƯỚC — 5 sample × 4 prompt × 1 thế hệ, vài phút.
#    Kiểm tra trọn bộ: dataset, .env/endpoint, GPU, cache. Output vào runs/de_smoke/ (tách biệt).
uv run python -m IT4906.de.run_de --config configs/de.yaml --smoke

# 2) FULL RUN — output vào runs/de/
uv run python -m IT4906.de.run_de --config configs/de.yaml

# Ghi đè config tạm thời (không sửa file), VD chạy ít sample hơn để đo thời gian:
uv run python -m IT4906.de.run_de --config configs/de.yaml --val-num-samples 50
```

### Chạy lâu trên server (dev100) — khuyến nghị dùng tmux

```bash
mkdir -p runs && tmux new -s de
uv run python -m IT4906.de.run_de --config configs/de.yaml 2>&1 | tee runs/de_log_$(date +%m%d_%H%M).txt
# Ctrl+B rồi D để thoát (chạy tiếp nền); quay lại: tmux attach -t de
```

### Chạy trên Kaggle

Bật GPU và Internet. Runner đọc trực tiếp split `val` của `MilitaryHospital175/VNMedical_bv175` từ Hugging Face bằng streaming. Nếu đã có Parquet, truyền `--data-root` trỏ đến thư mục chứa `val-*.parquet`, `data/val-*.parquet` hoặc `val/*.parquet`.

**Cell 1. Clone và cài dependencies**

```python
!git clone --branch main --depth 1 https://github.com/vohuutridung/IT4906.git /kaggle/working/IT4906
%cd /kaggle/working/IT4906
!bash deployment/kaggle/run.sh --mode setup
```

**Cell 2. Nạp Kaggle Secrets**

```python
import os
from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()
os.environ["HF_TOKEN"] = secrets.get_secret("HF_TOKEN")
os.environ["EVOLUTION_LLM_BASE_URL"] = secrets.get_secret("EVOLUTION_LLM_BASE_URL")
os.environ["EVOLUTION_LLM_API_KEY"] = secrets.get_secret("EVOLUTION_LLM_API_KEY")
```

Hai biến `EVOLUTION_LLM_*` cũng cấp URL và key cho Target LLM mặc định. Nếu chuyển riêng Evolution LLM sang OpenRouter qua `--evolution-provider openrouter`, nạp thêm secret bên dưới. Khi dùng MedGemma local, `HF_TOKEN` cần có quyền tải model.

```python
os.environ["OPENROUTER_API_KEY"] = secrets.get_secret("OPENROUTER_API_KEY")
```

**Cell 3. Kiểm tra Evolution API**

Ví dụ dưới đây dùng `Qwen3.5-9B` làm Evolution LLM. ID phải khớp với tên model trên endpoint.

```python
!bash deployment/kaggle/run.sh --mode check-evolution-api --evolution-model-id "Qwen3.5-9B"
```

Dùng cùng `--task` hoặc `--config`, `--evolution-provider`, `--evolution-model-id` và các override Evolution LLM như khi chạy `evolve`. Lệnh gửi một Chat Completion với tham số sinh đã cấu hình, không nạp dataset hay Target LLM. Chạy tiếp khi thấy `[evolution] API OK`. Với OpenRouter, thêm `--evolution-provider openrouter` và dùng ID model trên OpenRouter. Bỏ qua cell này nếu Evolution LLM chạy local.

**Cell tùy chọn. Chạy thử pipeline**

```python
!bash deployment/kaggle/run.sh \
  --mode smoke \
  --work-root /kaggle/working/it4906 \
  --evolution-model-id "Qwen3.5-9B"
```

Chạy thử qua OpenRouter với model mặc định:

```python
!bash deployment/kaggle/run.sh \
  --mode smoke \
  --work-root /kaggle/working/it4906-openrouter \
  --evolution-provider openrouter
```

**Cell 4. Chạy đầy đủ**

```python
!bash deployment/kaggle/run.sh \
  --mode evolve \
  --work-root /kaggle/working/it4906 \
  --evolution-model-id "Qwen3.5-9B"
```

`smoke` ghi vào `/kaggle/working/it4906/runs/de_smoke/`, còn `evolve` ghi vào `/kaggle/working/it4906/runs/de/`. Kết quả cuối là `best_prompt.json`. Để tiếp tục ở session mới, chép thư mục kết quả cũ vào đúng thư mục output và gọi lại `evolve` với cấu hình cũ. Runner tự tìm `checkpoint.json`.

Log notebook cho biết thế hệ và ứng viên đang xử lý, số mẫu đã sinh Findings, bước tính từng metric và lúc lưu checkpoint. Các bước chờ lâu in thêm dòng `chưa hoàn tất` khoảng mỗi 15 giây. Khi resume, log cho biết phản hồi và điểm nào được dùng lại.

Target qua API gửi một ảnh X-quang và prompt trong mỗi request. Điều chỉnh số request đồng thời qua `--set target_llm.api_concurrency N` (mặc định 2). Dùng `--target-model-id ID` để đổi sang model khác có hỗ trợ ảnh trên endpoint. Có thể đặt `target_llm.base_url_env` và `target_llm.api_key_env` để trỏ đến hai biến môi trường riêng. Nếu endpoint khác không cần tùy chọn thinking của Qwen, dùng `--set target_llm.extra_body null`.

Để chạy MedGemma trên hai GPU CUDA, thêm `--target-provider local --target-gpus 2`. Thêm `--target-batch-size 8` để mỗi GPU xử lý 8 mẫu mỗi lượt, tổng cộng tối đa 16 mẫu. BERTScore vẫn ưu tiên GPU 1 trong bước chấm fitness.

Thêm `--val-num-samples 50` để chấm trên 50 mẫu đầu của `val`, hoặc `--set de.iterations 3` để giảm số thế hệ. Mặc định là 200 mẫu và `smoke` vẫn giới hạn tối đa 5 mẫu. Khi đổi số mẫu, fitness được tính lại theo tập mới. Dùng một `--work-root` riêng nếu muốn giữ hai run để so sánh.

**Cell 5. Đánh giá prompt tốt nhất trên test**

```python
!bash deployment/kaggle/run.sh \
  --mode evaluate \
  --work-root /kaggle/working/it4906
```

Cell đọc `best_prompt.json` và cấu hình đã lưu của run rồi dùng cùng provider và model Target LLM để sinh Findings trên toàn bộ `test`. Kết quả nằm trong `runs/de/test_eval/` dưới `--work-root`, gồm `metrics.json` với BERTScore F1, ROUGE-L F1, fitness và corpus BLEU (SacreBLEU, thang 0–100), cùng `predictions.jsonl` chứa dự đoán và tham chiếu theo từng mẫu. Fitness dùng để chọn prompt trên `val` được ghi riêng trong `selection_fitness`.

Với run dùng Target LLM local, có thể thêm `--target-gpus 2` để dùng cả hai GPU khi sinh Findings trên test và `--target-batch-size N` để đổi batch size mỗi GPU cho lần đánh giá này. Nếu bỏ các cờ này, `evaluate` dùng giá trị đã lưu khi chạy `evolve`. Bước đánh giá giải phóng MedGemma trước khi tính metric.

Log đánh giá hiện số mẫu test có Findings sau mỗi batch, lúc nạp BERTScore, lúc tính BERTScore, ROUGE-L và BLEU, cùng đường dẫn `metrics.json`.

`--run-dir PATH` chọn thư mục run khác. `--eval-num-samples 5` đánh giá thử 5 mẫu đầu và lưu riêng trong `test_eval_first_5/`. Với kết quả cũ chưa có cấu hình lưu kèm, dùng `--config PATH` trỏ đến YAML đã dùng cho run đó. Nếu đã chạy `setup` trước khi có bước này, chạy lại `setup` để cài SacreBLEU.

**Cell 6. Đẩy toàn bộ thư mục kết quả lên Hugging Face**

Nạp `HF_TOKEN` có quyền ghi vào dataset `vohuutridung/IT4906-TTTH` trước khi chạy.

```python
!bash deployment/kaggle/run.sh \
  --mode push-results \
  --local-folder /kaggle/working/it4906/runs/de \
  --hf-folder runs/qwen35-9b
```

Nội dung `runs/de/`, gồm các thư mục con, được đưa trực tiếp vào `runs/qwen35-9b/` của repo. Script báo nếu run còn dở dang hoặc chưa có điểm trên toàn bộ tập test, rồi in URL commit sau khi upload.

### Chọn chiến lược khởi tạo quần thể

Dùng `--init-mode` trong script Kaggle hoặc `--set de.initial_mode` với CLI Python.

| Chế độ | 10 prompt trong quần thể ban đầu theo cấu hình mặc định |
|---|---|
| `human` (mặc định) | 10 prompt do người viết trong `prompts.txt` |
| `gpt` | 10 prompt đã lưu trong `prompts_auto.txt` |
| `random` | Rút 10 prompt phân biệt từ cả hai file theo `seed` |
| `top` | 10 prompt có fitness cao nhất sau khi chấm cả hai file trên `val` |
| `bottom` | 10 prompt có fitness thấp nhất sau khi chấm cả hai file trên `val` |

Với `human`, `gpt` và `random`, runner chọn prompt trước rồi mới chấm. Với cả năm chế độ, donor tốt nhất ban đầu được chọn trong quần thể đã khởi tạo. `smoke` dùng cùng chiến lược với quần thể 4 prompt.

## 6. Checkpoint & cache — đọc trước khi dọn dẹp

Tất cả nằm trong `runs/de/` (hoặc thư mục `de.cache_dir`):

| File | Vai trò |
|---|---|
| `checkpoint.json` | Lưu quần thể, lịch sử và trạng thái chọn donor của NumPy sau mỗi thế hệ |
| `run_config.json` | Cấu hình thực tế sau khi áp dụng các cờ CLI, gồm model ID và mã run |
| `evolution/<run_id>/` | Cấu hình kèm template, quần thể khởi tạo, phản hồi nguyên văn của từng ứng viên, điểm, quyết định giữ hoặc thay prompt, và kết quả cuối |
| `evolution/<run_id>/initial_population.json` | Danh sách ứng viên khởi tạo và điểm kèm nội dung prompt, cập nhật sau mỗi lần chấm. Quần thể P₀ xuất hiện khi hoàn thành chấm và chọn prompt |
| `checkpoint_stale.json` | Checkpoint sinh từ config KHÁC bị đổi tên thế này (chống trộn fitness 2 thang đo) — có thể xóa |
| `cache/<data_fp>/gen_cache_<fp>.jsonl` | Cache generation target 4B, tách theo nguồn dữ liệu, split và cấu hình sinh |
| `cache/<data_fp>/fitness_cache_<fp>.json` | Cache điểm fitness, tách theo nguồn dữ liệu, split và cấu hình metric |
| `stepN_pop.json` | Population + điểm sau mỗi thế hệ |
| `best_prompt.json` | **Kết quả cuối**: best_prompt, best_fitness, final_population có điểm từng prompt |

Mỗi phản hồi Evolution LLM được ghi trước khi chấm điểm. Khi bị ngắt giữa thế hệ, runner đọc lại các phản hồi đã lưu và chỉ chấm những ứng viên chưa ghi điểm. Chép cả thư mục run để giữ checkpoint, cache và lịch sử. Checkpoint cũ vẫn có thể tiếp tục từ thế hệ đã lưu, với lưu vết theo ứng viên bắt đầu từ lần resume đó.

Muốn chạy lại từ đầu: **đổi `de.cache_dir`** (VD `runs/de_v2`) — đừng xóa cache cũ (tra cứu so sánh).
Smoke luôn ghi vào `runs/de_smoke/`, không đụng full run.

## 7. Config chính (`configs/de.yaml`)

| Nhóm | Tham số | Giá trị | Ghi chú |
|---|---|---|---|
| seed | | 5 | official default |
| data | num_samples | 200 | 200 sample ĐẦU của val (thứ tự parquet gốc — cần nhóm xác nhận) |
| target_llm | api_concurrency | 2 | Số request API đồng thời |
| target_llm | batch_size | 4 | Số mẫu mỗi GPU khi chạy local |
| target_llm | dtype | bfloat16 | Kiểu trọng số khi chạy local |
| fitness | weight | 0.7 BERTScore + 0.3 ROUGE-L | chốt tạm 10/11, swappable qua config |
| evolution_llm | max_new_tokens | **1500** (official 1000) | ⚠️ lệch official: 27B trích-dẫn donors làm cắt cụt thẻ `<prompt>` (thật 12/11) |
| evolution_llm | temperature / top_p | 0.5 / 0.95 | official default |
| de | population_size / iterations | 10 / 10 | theo file TTTH |
| de | initial_mode | human | Có thể đổi sang `gpt`, `random`, `top` hoặc `bottom` |

## 8. Sự cố đã gặp thật (đã fix — gặp lại thì tra đây)

| Hiện tượng | Nguyên nhân | Đã xử lý |
|---|---|---|
| Output rỗng / fitness rác | fp16 → logits NaN trên Gemma3 (T4) | Chuyển bf16 emulated (`configs/de.yaml`) |
| CUDA OOM lúc prefill 27B | 2×T4: transformers tự trừ 10% max_memory → layer rơi CPU; mảnh vỡ allocator | `max_memory {0:4GiB, 1:14GiB}`, pin target lên GPU0, `empty_cache` mỗi lần sinh, giảm batch |
| OOM SigLIP (vision tower) | bf16 trên GPU sm<80 rớt backend "math" (O(n²)) | `cuda_compat.py`: attention tính fp16, trọng số vẫn bf16 |
| Offspring "rác 0.58" | 27B bỏ thẻ `<prompt>`, trả bản phân tích CoT → fallback dùng nguyên response | `parse_final_prompt` trả `""` → de_loop giữ prompt cũ, bỏ eval |
| Cache trả output cũ dù đã đổi config | Cache key thiếu cấu hình generation/metric | Fingerprint cấu hình vào cache key + checkpoint `run_fp` |
| `ValueError: not enough values to unpack` khi decode | transformers 5.x trả list | `batch_decode(...)[0]` |

## 9. Việc còn treo / cần quyết định

1. **Chặn full run qua API**: endpoint thật (base_url + model name + api_key) → điền `.env`.
2. **Full run** — người giữ quota/máy thực hiện (Kaggle ≤30h/tuần; dev100 nếu còn trống).
3. Nếu chạy `local`: chốt repo chính xác của 27B (config đang ghi ⚠️).
4. Nhóm review 2 điểm lệch official (§7) + dòng "Important" thêm vào template EvoPrompt.
5. Xác nhận `num_samples = 200` đầu val là đúng thỏa thuận nhóm.
6. PR `feat/de-med-findings` → `main` sau khi review.
