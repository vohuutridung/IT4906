# IT4906 — Tối ưu prompt bằng thuật toán tiến hóa

HF repo: [vohuutridung/IT4906-TTTH](https://huggingface.co/datasets/vohuutridung/IT4906-TTTH)

Repo hỗ trợ tối ưu prompt trên VNMedical_bv175, SAMSum, SST-2, AG News và Flickr30k.

## Kaggle notebooks

| Phương pháp | Notebook Kaggle | Mô tả |
|---|---|---|
| DE — EvoPrompt | [it4906-pipeline](https://www.kaggle.com/code/vohuutridung/it4906-pipeline) | Pipeline DE |
| Random Search (Best-of-10) | [IT4906 Random Search](https://www.kaggle.com/code/drakan02/it4906-random-search-50-val-and-full-test) | Chấm 10 prompt trên 50 mẫu validation, chọn p*, đánh giá trên toàn bộ test |
| Hill Climbing | [IT4906 Hill Climbing](https://www.kaggle.com/code/drakan02/it4906-hill-climbing-50-val-and-full-test) | 1 prompt khởi tạo + 9 lượt cải tiến, cùng ngân sách 10 lần chấm fitness |
| APE | [IT4906 APE](https://www.kaggle.com/code/drakan02/it4906-ape-50-val-and-full-test) | 10 prompt ban đầu, 2 thế hệ paraphrase; 30 lần chấm fitness |

Các notebook baseline dùng MedGemma 1.5 4B làm Target LLM, cùng 50 mẫu validation, fitness `0.7 × BERTScore F1 + 0.3 × ROUGE-L F1`, và đánh giá prompt đã chọn trên toàn bộ test. Mỗi notebook Kaggle có runtime dataset private riêng.

README cho từng thuật toán và hướng dẫn chạy nằm cạnh runner: [RS](src/IT4906/rs/README.md), [Hill Climbing](src/IT4906/hc/README.md), [APE](src/IT4906/ape/README.md).

## Cài đặt

```bash
uv sync
uv add huggingface_hub
```

## Tải dataset

DE đọc trực tiếp `MilitaryHospital175/VNMedical_bv175` từ Hugging Face theo mặc định. Nếu muốn có bản Parquet local để chạy offline hoặc mở notebook EDA, tải riêng bằng lệnh sau.

```bash
uv run python data/med_findings_gen/download_data.py
```

Các shard Parquet sẽ được lưu tại `data/med_findings_gen/VNMedical_bv175/data/`. Dữ liệu lớn này được loại khỏi Git; tải lại bằng script sau khi clone repo.

## Phân tích (EDA)

Mở `data/med_findings_gen/EDA/01_vnmedical_data_analysis.ipynb` trong Jupyter hoặc VS Code và chạy các cell từ trên xuống. Notebook đọc các cột metadata/văn bản để tránh nạp ảnh gốc vào bộ nhớ; phần xem ảnh sử dụng mẫu trong `data/med_findings_gen/sample/`.

## Chọn task thực nghiệm

Dùng `--task` để chọn một profile trong `configs/tasks/`. Runner ghép profile dataset với YAML của phương pháp DE, RS, HC hoặc APE trong `configs/methods/`. `--config` tiếp tục nhận file YAML đầy đủ của các run cũ. Lệnh DE cũ dùng `configs/de.yaml` và thư mục `runs/de`.

| `--task` | Bài toán | Dev | Test | Target local | Fitness | Metric báo cáo trên test |
|---|---|---|---|---|---|---|
| `sst2` | Sentiment classification | 50 dòng đầu của `train` | Toàn bộ `validation` có nhãn | Qwen2.5-3B-Instruct | Accuracy | Accuracy, Macro-F1 |
| `agnews` | Topic classification | 50 dòng đầu của `train` | Toàn bộ `test` | Qwen2.5-3B-Instruct | Accuracy | Accuracy, Macro-F1 |
| `flickr30k` | Image captioning | 50 ảnh đầu của `test` | 10.000 ảnh kế tiếp trong `test` | Qwen3.5-4B | CIDEr | BLEU-4, METEOR, ROUGE-L, CIDEr |

Phân loại chấm dự đoán sau khi chuẩn hóa nhãn và tính Macro-F1 trên toàn bộ các lớp. Output rỗng hoặc không xác định được một nhãn hợp lệ tính là sai. Flickr30k chấm mỗi ảnh với cả năm caption tham chiếu bằng bộ metric COCO. Các metric lưu theo thang gốc của thư viện. Chạy `--mode setup` để cài dependency và kiểm tra `java -version` trước khi chạy Flickr30k.

AG News thêm yêu cầu trả đúng một nhãn sau nội dung bài báo, áp dụng cho mọi prompt ở dev và test. 50 dòng `train` đầu trong bản dataset đã chọn đều thuộc nhãn `Business`, nên Accuracy trên dev đo khả năng phân loại các mẫu Business của tập này.

```bash
bash deployment/kaggle/run.sh --mode smoke --task flickr30k --evolution-model-id Qwen3.5-9B
bash deployment/kaggle/run.sh --mode evolve --task flickr30k --evolution-model-id Qwen3.5-9B
bash deployment/kaggle/run.sh --mode evaluate --task flickr30k
```

Đổi `flickr30k` thành `sst2` hoặc `agnews` để chạy phân loại. Dùng `--eval-num-samples N` để rút ngắn lượt test. `metrics.json` và `predictions.jsonl` nằm trong `test_eval/` hoặc `test_eval_first_N/` của thư mục run.

### SAMSum

DE chọn prompt trên **200 hội thoại đầu của split validation** trong `knkarthick/samsum`. Mỗi input gồm instruction và trường `dialogue`. Trường `summary` là đáp án để chấm. Prompt thắng được đánh giá trên **toàn bộ split test**. Mặc định chạy target `Qwen/Qwen3.5-4B` local, greedy, tắt thinking. Dùng `--target-provider openai` nếu endpoint phục vụ model với tên `Qwen3.5-4B`.

Fitness bằng `0.5 × (ROUGE-1 F1 + ROUGE-2 F1 + ROUGE-L F1) / 3 + 0.5 × BERTScore F1`. Các ROUGE F1 dùng stemming tiếng Anh và lấy trung bình trên từng hội thoại. BERTScore dùng `roberta-large`, F1 gốc. Output rỗng được 0 điểm trên mẫu đó. Test lưu bốn metric và fitness trong `test_eval/metrics.json`, từng prediction và reference trong `test_eval/predictions.jsonl`.

Chạy từ thư mục gốc trên Kaggle sau bước setup, với Evolution API đã cấu hình.

```bash
bash deployment/kaggle/run.sh --mode check-evolution-api --task samsum --evolution-model-id Qwen3.5-9B
bash deployment/kaggle/run.sh --mode smoke --task samsum --evolution-model-id Qwen3.5-9B
bash deployment/kaggle/run.sh --mode evolve --task samsum --evolution-model-id Qwen3.5-9B
bash deployment/kaggle/run.sh --mode evaluate --task samsum
```

DE dùng pool `data/samsum/prompts.txt` khi `--init-mode human` (mặc định), `prompts_auto.txt` khi `gpt`, và cả hai pool khi `random`, `top` hoặc `bottom`. Kết quả nằm trong `<work-root>/runs/samsum/de` (smoke dùng `de_smoke`). Dùng cùng `--work-root` cho evolve và evaluate. Có thể truyền `--data-root` trỏ đến thư mục chứa `validation.csv` và `test.csv` để đọc SAMSum offline.

Các baseline nhận cùng tên task, mặc định dùng pool GPT. Ví dụ:

```bash
PYTHONPATH=src python -m IT4906.rs.run_random_search --task samsum
PYTHONPATH=src python -m IT4906.hc.run_hill_climbing --task samsum --stage validation
PYTHONPATH=src python -m IT4906.ape.run_ape --task samsum --stage validation
```

Với HC và APE, chạy lại cùng lệnh với `--stage test` để chấm prompt đã lưu. RS mặc định chạy cả validation và test. Khi thêm dataset tóm tắt khác, tạo một YAML trong `configs/tasks/`, đặt `input_column`, `reference_column`, split, pool và cấu hình chấm tương ứng.

## Chạy DE trên Kaggle

Notebook DE gọi `bash deployment/kaggle/run.sh --mode MODE`. Sau khi nạp secrets, chạy `check-evolution-api` với cùng task, provider và model như `evolve` để kiểm tra bằng một request trước khi chấm prompt pool. Có thể nối hai lệnh bằng `&&` để chỉ chạy `evolve` khi API phản hồi thành công. Các cell mẫu nằm trong mục [Chạy trên Kaggle](src/IT4906/de/HANDOVER.md#chạy-trên-kaggle). Hướng dẫn cho các baseline RS/HC/APE nằm trong README tương ứng ở `src/IT4906/`.

## Prompt

- `data/med_findings_gen/prompts.txt`: 10 prompt do người viết, dùng mặc định cho DE.
- `data/med_findings_gen/prompts_auto.txt`: 10 prompt tự động, dùng cho chế độ `gpt`.
