# Danh mục tổng hợp toàn bộ các lệnh trong dự án FlexSDS (D22 PTIT)

- **Ngày cập nhật:** 2026-12-04
- **Mốc mã nguồn đối chiếu:** nhánh `prod` (`flexsds 0.4.0`, vLLM `0.30.0`)
- **Nguyên tắc:** Mọi lệnh, cờ và hành vi dưới đây đều được đối chiếu trực tiếp từ mã nguồn ([`src/flexsds/cli/main.py`](../../src/flexsds/cli/main.py), [`src/flexsds/cli/wizard.py`](../../src/flexsds/cli/wizard.py), [`src/flexsds/cli/benchmark.py`](../../src/flexsds/cli/benchmark.py), [`src/flexsds/cli/serving_session.py`](../../src/flexsds/cli/serving_session.py), [`src/api/README.md`](../../src/api/README.md), [`web/package.json`](../../web/package.json), `scripts/`, `experiments/`).
- **Phạm vi:** Chỉ ghi lệnh chạy được trên `prod`. Công cụ của các mốc M1–M5 đã bỏ khỏi `prod` và vẫn còn ở nhánh `develop` (mục 3.2 và 4.3).

---

## 1. FlexSDS CLI (`flexsds`)

> **Cài đặt:** Dùng gói trên PyPI, hoặc cài ở chế độ editable từ thư mục gốc `do-an-ptit-d22/`:
> ```bash
> pip install -U flexsds
> pip install -e .
> # Hoặc chạy trực tiếp không cần cài (Windows: PYTHONPATH="src;."):
> PYTHONPATH=src:. python3 -m flexsds.cli.main <lệnh>
> ```

### 1.1. Danh mục 4 cấu hình GPU Modal trong CLI

| Tầng (Tier) | Tên CLI (`--gpu`) | Tài nguyên Modal SDK | VRAM | Kiến trúc | Giá tham chiếu (`modal.com/pricing`) | Dtype / Quant AWQ |
|---|---|---|---:|---|---|---|
| Low | `T4` | `T4` | 16 GB | `sm_75` | `$0.000164/s` (`~$0.59/h`) | `half` / `awq` (tự động FP16) |
| Medium *(mặc định)* | `A10` | `A10` | 24 GB | `sm_86` | `$0.000306/s` (`~$1.10/h`) | `bfloat16` / `awq_marlin` |
| High | `L40S` | `L40S` | 48 GB | `sm_89` | `$0.000542/s` (`~$1.95/h`) | `bfloat16` / `awq_marlin` |
| High | `A100` | `A100-80GB` | 80 GB | `sm_80` | `$0.000694/s` (`~$2.50/h`) | `bfloat16` / `awq_marlin` |

> **Lưu ý:** `A10G` là tên cũ của `A10`, vẫn được nhận. `L4` và `A100-40GB` không còn trong danh mục. Ở chế độ Google Colab, việc chọn GPU chỉ là gợi ý ước lượng VRAM cho notebook tải lên, không tự cấp phát GPU.
>
> **Hồ sơ chi phí đi kèm gói** (`src/flexsds/profiles/`, schema `flexsds-step-v1`): T4, A10 và A100-80GB dựng từ telemetry của chiến dịch đo; L40S là hồ sơ khởi đầu dựng từ hiệu chuẩn thành phần.

### 1.2. Tùy chọn chung và chế độ tương tác (wizard)

| Lệnh | Mục đích | Ghi chú |
|---|---|---|
| `flexsds` | Mở wizard tương tác | Menu chính gồm **5 mục**: *Launch serving*, *Detect hardware*, *Measure & available profile GPU*, *Delete Modal token*, *Running endpoint*. |
| `flexsds --help` / `flexsds -h` | Xem trợ giúp tổng quát | Thoát mã `0`, không chạm phần cứng. |
| `flexsds --version` / `flexsds -v` | Hiển thị phiên bản gói | Hiện tại `0.4.0`. |
| `flexsds <subcommand> --help` | Xem đầy đủ cờ của từng lệnh con | Ví dụ: `flexsds serve --help`, `flexsds benchmark --help`. |

Trong *Measure & available profile GPU*:
- *Measure now*: chọn *GPU cost profile (calibration)* trên Modal hoặc CUDA cục bộ, hoặc *Multi-GPU benchmark (3 nodes × 4 GPUs)*.
- *Import hardware profile*: nhập hồ sơ bằng cách dán JSON, hoặc đưa đường dẫn tệp hay URL. Đây là nơi duy nhất nhập hồ sơ; CLI không có lệnh con `profile import`.

Bảng *Compatibility Report* trước khi launch chỉ còn 7 dòng thông tin cấu hình.

### 1.3. Phát hiện phần cứng, kiểm tra model và đo profile GPU

| Lệnh | Các cờ hỗ trợ | Mục đích |
|---|---|---|
| `flexsds detect` | *(không có cờ)* | Phát hiện phần cứng máy hiện tại (GPU CUDA, kiến trúc `sm_*`, VRAM trống; không có CUDA thì báo CPU/RAM). |
| `flexsds inspect [model]` | `--eagle-version {1,2,3,3.1}`<br>`--method <policy>` | Nhận diện phương pháp suy đoán (EAGLE-1/2/3/3.1, draft model) từ Hugging Face hoặc thư mục cục bộ, hoặc kiểm tra policy tường minh (`ngram`, `jacobi`). |
| `flexsds profile` | `--measure`<br>`--target <model>` (mặc định `Qwen/Qwen2.5-7B-Instruct-AWQ`)<br>`--draft <model>` (mặc định `duckhoi/qwen2.5-7b-eagle3.1-speculator`)<br>`--model <override>` (thay `--target` khi đo)<br>`--measure-mode {fast,full}` (mặc định `full`: 50 lần lặp; `fast`: 5)<br>`--batches <danh sách>` (phần đầu của `1,2,4,8,16,32`, mặc định tất cả)<br>`--gpu-memory-utilization <0.50..0.98>` (mặc định `0.85`)<br>`--backend {local,modal}` (mặc định `local`)<br>`--gpu {T4,A10,L40S,A100}` (mặc định `A10`) | Không có `--measure`: tra hồ sơ của GPU trên máy này. Chưa có hồ sơ đo thì báo `No measured profile ...` và thoát mã `1`.<br>Có `--measure`: đo chi phí thành phần theo `K ∈ [0..4] × B ∈ [1, 2, 4, 8, 16, 32]`, dựng hồ sơ bước `flexsds-step-v1` và lưu vào `~/.flexsds/profiles/`. |

Ví dụ đo hồ sơ trên Modal (tốn GPU):
```bash
flexsds profile --measure --backend modal --gpu A10 --measure-mode full
flexsds profile --measure --backend modal --gpu L40S --measure-mode fast
flexsds profile --measure --backend modal --gpu A100 --measure-mode fast
flexsds profile --measure --backend modal --gpu T4 --measure-mode fast --batches 1,2,4,8
```

> **Lưu ý:**
> - Cờ cũ `--benchmark` của lệnh này đã đổi thành `--measure`, không có tên thay thế.
> - T4 phải dùng `--batches 1,2,4,8`: lô 16 hết bộ nhớ khi prefill.
> - Tệp `flexsds-component-v2` là kết quả đo thô, không dùng trực tiếp khi phục vụ. Muốn dùng thì nhập qua wizard để chuyển thành hồ sơ bước.

### 1.4. Quản lý xác thực và tài khoản dịch vụ

| Lệnh | Các cờ hỗ trợ | Mục đích |
|---|---|---|
| `flexsds auth status` | *(không có cờ)* | Xem trạng thái (đã che ký tự) các token lưu ngoài repo (`~/.flexsds/credentials`). |
| `flexsds auth login` | `--provider {modal,huggingface,cloudflare}` (mặc định `modal`)<br>`--key <key_name>`<br>`--token <value>` *(bỏ trống để nhập ẩn)* | Lưu token dịch vụ an toàn. |
| `flexsds auth logout` | `--provider <name>` *(bỏ trống để xóa hết)* | Xóa thông tin đăng nhập đã lưu cục bộ. |
| `flexsds clear modal` | Tham số bắt buộc `modal` | Ngắt kết nối tài khoản Modal cục bộ (xóa token FlexSDS và profile Modal hiện hành). |

### 1.5. Khởi chạy serving (`flexsds serve`) và menu sau khi deploy

> **Quy tắc mặc định:** `flexsds serve` bật **Speculative Decoding + Hardware-Adaptive (R6 v2: chọn K cho cả lô theo hồ sơ chi phí bước)** trên backend `modal`, GPU mặc định `A10`.
>
> **Phải hiệu chuẩn trước:** mọi chế độ (adaptive, static, vanilla) đều cần GPU đã có hồ sơ `flexsds-step-v1`. Chưa có thì lệnh bị chặn. Không còn công thức ước lượng dự phòng.
>
> Khi endpoint Modal sẵn sàng, menu phiên làm việc có **3 lựa chọn**:
> 1. `Watch log`: xem log server trực tiếp.
> 2. `Realtime chat with deployed LLM`: trò chuyện streaming ngay trên CLI.
> 3. `Export API config JSON (for web demo)`: xuất tệp JSON không chứa secret, dùng với nút *Nhập từ `serving_config.json`* trên web.

| Cờ của `flexsds serve` | Kiểu / Giá trị mặc định | Ý nghĩa |
|---|---|---|
| `--target <model>` | `str` | ID Hugging Face hoặc đường dẫn mô hình đích. |
| `--draft <model>` | `str` | ID Hugging Face hoặc đường dẫn mô hình nháp / đầu EAGLE. |
| `--backend` | `{modal,local,colab}` (mặc định `modal`) | Nền tảng triển khai (`colab` chỉ sinh và hướng dẫn notebook tải lên). |
| `--gpu` | `{T4,A10,L40S,A100}` (mặc định `A10`) | Loại GPU cấp phát trên Modal (`A100` ánh xạ `A100-80GB`) và ngân sách VRAM ước lượng. |
| `--port` | `int` (`1..65535`, mặc định `8000`) | Cổng máy chủ HTTP tương thích OpenAI. |
| `--max-num-seqs` | `int > 0` (mặc định `32`) | Số request chạy đồng thời tối đa. |
| `--max-model-len` | `int > 0` (mặc định `4096`) | Độ dài ngữ cảnh tối đa mỗi sequence. W1_V3 cần `8192`. |
| `--scaledown-window` | `int` (`2..3600` giây, mặc định `300`) | Modal: thời gian giữ GPU sau request cuối. |
| `--eagle-version` | `{1,2,3,3.1}` | Chỉ định phiên bản EAGLE khi checkpoint cũ dùng chung metadata. |
| `--background` | cờ bật | Chạy máy chủ local dưới nền và ghi PID vào `.flexsds.pid` (Linux/macOS). |
| `--deploy` | cờ bật | Triển khai lâu dài trên Modal (`modal deploy` thay vì `modal serve`). |
| `--allow-oom-risk` | cờ bật | Bỏ qua cảnh báo ước lượng VRAM (các lỗi tương thích khác vẫn chặn). |
| `--no-adaptive` | cờ bật | Tắt Hardware-Adaptive, chạy Static Speculative Decoding. |
| `--match-adaptive-runtime` | cờ bật *(cần `--no-adaptive` hoặc `--vanilla`)* | Cho Static/Vanilla chạy cùng hợp đồng V1 eager với Adaptive để so sánh công bằng. |
| `--vanilla` | cờ bật *(ngụ ý `--no-adaptive`, cấm kèm `--draft`)* | Chạy đối chứng chỉ có mô hình đích. |
| `--no-prefix-caching` | cờ bật | Thêm `--no-enable-prefix-caching` cho vLLM. |
| `--static-k <K>` | `int` (`1..8`, cần `--no-adaptive`, cấm kèm `--vanilla`) | Đặt số token nháp cố định. |
| `--no-step-telemetry` | cờ bật | Tắt ghi log từng bước (`ADAPTIVE_STEP_TELEMETRY_PATH`). |
| `--dry-run` | cờ bật | Chỉ in lệnh và nhãn `Execution contract:`, không khởi chạy server. |
| `--allow-fallback` | cờ bật *(deprecated)* | Không còn tác dụng. |

#### Bộ 4 lệnh chuẩn để đối chứng trên Modal A10

```bash
# 1. Adaptive EAGLE-3.1 (R6 v2: chọn K động theo hồ sơ A10)
flexsds serve --backend modal --gpu A10 \
  --target Qwen/Qwen2.5-7B-Instruct-AWQ \
  --draft duckhoi/qwen2.5-7b-eagle3.1-speculator \
  --no-prefix-caching

# 2. Static EAGLE-3.1 (K=3 cố định như làn static của chiến dịch, cùng V1 eager)
flexsds serve --backend modal --gpu A10 \
  --target Qwen/Qwen2.5-7B-Instruct-AWQ \
  --draft duckhoi/qwen2.5-7b-eagle3.1-speculator \
  --no-adaptive --match-adaptive-runtime --static-k 3 --no-prefix-caching

# 3. Vanilla chỉ có mô hình đích (cùng V1 eager)
flexsds serve --backend modal --gpu A10 \
  --target Qwen/Qwen2.5-7B-Instruct-AWQ \
  --vanilla --match-adaptive-runtime --no-prefix-caching

# 4. Static EAGLE-3.1 mặc định của vLLM (không ép V1 eager)
flexsds serve --backend modal --gpu A10 \
  --target Qwen/Qwen2.5-7B-Instruct-AWQ \
  --draft duckhoi/qwen2.5-7b-eagle3.1-speculator \
  --no-adaptive
```

Thêm `--dry-run` để xem trước mà không tốn GPU. Nhãn `Execution contract:` lần lượt là `adaptive-eager-v1+no-prefix-cache`, `static-matched-eager-v1+no-prefix-cache`, `vanilla-matched-eager-v1+no-prefix-cache`, `static-default`.

### 1.6. Chiến dịch benchmark đa phần cứng (`flexsds benchmark`)

> **Ma trận chuẩn:** 4 GPU (`T4`, `A10`, `L40S`, `A100`) × 3 node (`W1_V3`, `W2`, `W3`) × 3 làn (`vanilla`, `static`, `adaptive`). Mỗi ô gồm 3 request làm nóng + 5 lần lặp × 32 request (= 160 request đo). Mỗi GPU dùng **một container** chạy tuần tự cả 3 làn trên cùng một card, qua app Modal `flexsds-benchmark`:
> - `--mode full`: concurrency `(1, 2, 4, 8, 16, 32)` → **216 ô** (34.560 request đo).
> - `--mode fast`: concurrency `(1, 8, 32)` → **108 ô** (17.280 request đo).
>
> `run` cần chạy trong bản git checkout của repo (commit đã ghi nhận).

| Cờ của `flexsds benchmark` | Kiểu / Giá trị mặc định | Ý nghĩa |
|---|---|---|
| `action` (vị trí 1) | `{plan,run,status,validate,aggregate,stop}` (mặc định `plan`) | Hành động trong vòng đời chiến dịch (`status`/`validate`/`aggregate` bắt buộc `--campaign-id`). |
| `--mode` | `{full,fast}` (mặc định `full`) | Chọn lưới concurrency đầy đủ (216 ô) hay nhanh (108 ô). |
| `--campaign-id <id>` | `str` | Mã chiến dịch, đóng băng tại `experiments/runs/flexsds_bench/<id>/plan.json`. |
| `--execution-sha <sha>` | 40-hex Git SHA | Commit nguồn đóng băng (mặc định `HEAD`). |
| `--gpus` | `all` hoặc danh sách `T4,A10,L40S,A100` | Chọn toàn bộ 4 GPU hoặc tập con. |
| `--workloads` | `all` hoặc danh sách `W1_V3,W2,W3` | Chọn toàn bộ 3 node hoặc tập con. |
| `--lanes` | `all` hoặc danh sách `vanilla,static,adaptive` | Chọn toàn bộ 3 làn hoặc tập con. |
| `--concurrencies` | danh sách con của lưới đang chọn | Chỉ đo một số mức, ví dụ `8`. |
| `--replace-rows-from <id>` | `str` (dùng với `aggregate`) | Lấy các hàng đo lại (đủ làn, cùng một card) của chiến dịch khác để thay hàng tương ứng. |
| `--target`, `--draft`, `--draft-method` | Mặc định `Qwen/Qwen2.5-7B-Instruct-AWQ` + `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`) | Ghi đè cặp mô hình và phương pháp (`eagle`, `eagle3`, `draft_model`). |
| `--static-k`, `--adaptive-max-k` | Mặc định `3` và `4` (`1..8`) | K cố định của làn `static` và trần K của làn `adaptive`. |
| `--profile-dir <dir>` | `path` | Thư mục bổ sung để tìm hồ sơ chi phí. |
| `--auto-calibrate`, `--calibrate-mode` | cờ bật, `{fast,full}` (mặc định `fast`) | Tự hiệu chuẩn các GPU còn thiếu hồ sơ trước khi chạy. |
| `--retry-failed` | cờ bật | Gửi lại các ô bị lỗi trước đó. |
| `--yes` | cờ bật | Không hỏi lại trước khi tốn GPU trên Modal. |
| `--allow-uncommitted` | cờ bật | Cho phép đo bản chưa commit (ghi mã băm nguồn thay cho commit). |
| `--dry-run`, `--json` | cờ bật | Xem trước ma trận và tình trạng hồ sơ của 4 GPU (`--json` in JSON thuần), không gọi Modal. Không dùng với `status`/`validate`/`aggregate`. |

```bash
# Xem trước ma trận full (216 ô) và fast (108 ô), không tốn GPU
flexsds benchmark --mode full --dry-run
flexsds benchmark --mode fast --dry-run --json

# Chạy chiến dịch fast trên ba GPU của bảng số chính thức (tốn GPU)
flexsds benchmark run --mode fast --gpus T4,A10,A100 --campaign-id flexsds-fast-v1

# Theo dõi, xác thực và tổng hợp (tính speedup so với vanilla riêng từng GPU)
flexsds benchmark status --campaign-id flexsds-fast-v1
flexsds benchmark validate --campaign-id flexsds-fast-v1
flexsds benchmark aggregate --campaign-id flexsds-fast-v1

# Dừng: có --campaign-id thì chỉ hủy chiến dịch đó; không có thì dừng cả app và mọi chiến dịch
flexsds benchmark stop --campaign-id flexsds-fast-v1
flexsds benchmark stop
```

### 1.7. Tương tác, giám sát và dừng server local

| Lệnh | Các cờ hỗ trợ | Mục đích |
|---|---|---|
| `flexsds chat` | `--endpoint <url>` (mặc định `http://localhost:8000/v1`)<br>`--model <name>`<br>`--temperature <float>` (mặc định `0.0`) | Mở phiên chat streaming với endpoint đang phục vụ. |
| `flexsds monitor` | `--trace-file <path>` (mặc định `telemetry/serving_trace.jsonl`)<br>`--refresh-rate <sec>` (mặc định `1.0`) | Theo dõi trực tiếp file log JSONL telemetry. |
| `flexsds stop` | *(không có cờ)* | Dừng tiến trình local chạy nền theo `.flexsds.pid` (Linux/macOS). Không dừng endpoint Modal. |

---

## 2. Web demo (Backend FastAPI và Frontend Next.js)

Bản đang chạy: web `https://flexsds-benchmark.vercel.app`, API `https://ptit-invoice-api.onrender.com`.

### 2.1. Backend FastAPI (`src/api/`)

```bash
# Khởi chạy API cục bộ (danh sách biến đầy đủ trong src/api/README.md và render.yaml)
DEMO_KEY=... DEMO_DATABASE_URL=... DEMO_READER_DATABASE_URL=... \
  MODAL_PROXY_TOKEN_ID=... MODAL_PROXY_TOKEN_SECRET=... \
  uvicorn src.api.main:build_app --factory --port 8000

# Deploy dịch vụ OCR thư viện (CPU) trên Modal
modal deploy -m experiments.modal_ocr_lib
```

- Deploy API: trên Render, chọn *Manual Deploy* (cấu hình trong `render.yaml`).
- Script nạp dữ liệu mồi `scripts/seed_demo_db.py` và bộ chấm `scripts/eval_demo_questions.py` nằm ở nhánh `develop`.

### 2.2. Frontend Next.js (`web/`)

Chạy trong thư mục `do-an-ptit-d22/web/`:

| Lệnh | Mục đích |
|---|---|
| `NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev` | Chạy máy chủ phát triển Next.js |
| `npm run build` | Build production |
| `npm run start` | Khởi chạy bản build production |
| `npm run lint` | Kiểm tra ESLint |
| `npm test` | Chạy unit test Vitest một lượt (`85/85` ngày 03/12) |
| `npm run check:bundle` | Quét bản build để chắc chắn không lộ thông tin đăng nhập (chạy sau `npm run build`) |
| `npx vercel@65.14.0 deploy --prod --yes` | Deploy lên Vercel (dự án không nối Git, phải deploy bằng lệnh) |

---

## 3. Pipeline hóa đơn VAT (Node 1 → Node 2 → Node 3) và dữ liệu (`scripts/`)

### 3.1. Lệnh có trên `prod`

| Lệnh | Mục đích |
|---|---|
| `python3 scripts/check_invoice_contract.py` | Kiểm tra hợp đồng hóa đơn (JSON Schema, Pydantic, SQLite, ví dụ). Ghi kết quả vào `experiments/results/m4_03_invoice_contract_summary.json`. |
| `python3 scripts/validate_invoice_schema.py <tệp.json> [...]` | Kiểm tra JSON trích xuất theo schema hóa đơn và các luật ngữ nghĩa; thoát mã `1` nếu có tệp sai. |
| `python3 scripts/init_invoice_sqlite.py <db_path> [--load-example] [--replace]` | Khởi tạo CSDL SQLite mẫu cho hóa đơn, có thể nạp hóa đơn ví dụ. |

### 3.2. Công cụ chỉ còn ở nhánh `develop`

Các script dựng dữ liệu và chạy pipeline theo mốc: `prepare_mcocr_devset.py`, `build_w1_v3_workload.py`, `build_w2_w3_workloads_v2.py`, `check_w1_dataset.py`, `build_node1_requests.py`, `run_node1_extractor.py`, `evaluate_node1_lanes.py`, `run_pipeline_e2e.py`, `seed_demo_db.py`, `eval_demo_questions.py`, `build_full_srs_excel.py`, `build_sdd_excel.py`. Muốn dùng: `git worktree add ../d22-develop origin/develop`.

---

## 4. Thực nghiệm và công cụ đo (`experiments/`)

### 4.1. Chiến dịch benchmark đa GPU

- `python3 -m experiments.run_benchmark_campaign plan|run|status|validate|aggregate|stop --campaign-id <id> --mode full|fast`: bộ điều phối mà `flexsds benchmark` gọi tới, trên app Modal `flexsds-benchmark` ([`experiments/modal_benchmark_runner.py`](../../experiments/modal_benchmark_runner.py), [`experiments/bench_gpu_session.py`](../../experiments/bench_gpu_session.py)).
- `python3 -m experiments.benchmark_harness --model <tên> --endpoint <url> --workload-file <jsonl> --environment-profile <profile> ...`: bộ bắn tải SSE bất đồng bộ. Profile môi trường: `modal-t4-v1`, `modal-a10-v1`, `modal-l40s-v1`, `modal-a100-v1`, và ba profile cũ `m1-t4-cu130-v1`, `m3-l4-modal-v1`, `m4-a100-colab-v1`.
- `python3 -m experiments.aggregate_results --raw <jsonl> [...] [--output-csv <csv>] [--overwrite] [--check-m2]`: tổng hợp TTFT/TPOT/E2E/throughput/$\alpha$/$\tau$/VRAM và speedup so với vanilla.
- `python3 -m experiments.modal_vram_join`: ghép mẫu VRAM của server vào JSONL thô của bộ bắn tải.

### 4.2. Hồ sơ chi phí và kiểm chứng

- `python3 -m experiments.build_step_cost_profile --gpu <GPU> --campaign <id> --out-dir <dir> [--summary <summary.json>] [--component-profile <json>]`: dựng hồ sơ `flexsds-step-v1` từ telemetry làn adaptive của một chiến dịch.
- `python3 -m experiments.replay_r6_batch_k [--out-dir <dir>] [--margin <m>]`: phát lại quyết định chọn K của R6 trên telemetry đã ghi, không cần GPU.
- [`experiments/lossless_verifier.py`](../../experiments/lossless_verifier.py): thư viện so khớp từng token giữa Vanilla và Adaptive ở `temperature = 0`; gọi từ Python, không có dòng lệnh riêng.
- `python3 -m experiments.protocol_b`, `python3 -m experiments.m005_ab`: công cụ chẩn đoán lossless của M2-03 (hướng dẫn trong `docs/runbooks/m2-03-*.md`).

### 4.3. Công cụ lịch sử chỉ còn ở nhánh `develop`

Chiến dịch M3-05 và M5-01 (`run_m3_campaign`, `run_m5_campaign`), bộ chấm và profiler M4 (`m4_readiness`, `m4_lossless`, `m4_cost_profiler`, `async_lineage_runtime_probe`), các script chạy từng làn (`scripts/launch_lane*.sh`, `scripts/switch_lane.sh`) cùng bằng chứng gốc của chúng.

---

## 5. Kiểm thử tự động (`pytest` và `vitest`)

Chạy từ thư mục `do-an-ptit-d22/` (Windows: thay `PYTHONPATH=src:.` bằng `PYTHONPATH="src;."`):

```bash
# 1. Toàn bộ (04/12: 1953 đạt, 4 bỏ qua vì chỉ chạy trên Linux/macOS)
PYTHONPATH=src:. pytest -q -rs

# 2. CLI: danh mục GPU, wizard, phiên Modal, lưới benchmark, mẫu JSON cho web
PYTHONPATH=src:. pytest \
  tests/test_modal_gpu_catalog.py \
  tests/test_modal_session_ux.py \
  tests/test_benchmark_campaign.py \
  tests/test_cli_menu_help.py \
  tests/test_cli_wizard_flow.py \
  tests/test_web_cli_sample.py -v

# 3. Bộ điều khiển R6 v2, hồ sơ chi phí bước và cổng hiệu chuẩn
PYTHONPATH=src:. pytest \
  tests/test_choose_batch_k.py \
  tests/test_r6_batch_k_selection.py \
  tests/test_r6_geometric_mle_and_telemetry_io.py \
  tests/test_step_profile.py \
  tests/test_step_profile_loading.py \
  tests/test_step_cost_correction.py \
  tests/test_planner_cost_correction.py \
  tests/test_calibration_gate.py \
  tests/test_no_cost_guessing.py \
  tests/test_serving_profile_guard.py \
  tests/test_hardware_cost_driven_controller.py \
  tests/test_hardware_profiler_benchmark.py \
  tests/test_profile_import.py -q

# 4. Triển khai Modal, EAGLE và máy chủ local
PYTHONPATH=src:. pytest \
  tests/test_modal_runner_cli.py \
  tests/test_modal_runner_config.py \
  tests/test_modal_packaging_contract.py \
  tests/test_modal_app_container_paths.py \
  tests/test_modal_image.py \
  tests/test_modal_onboarding.py \
  tests/test_matched_execution_contract.py \
  tests/test_eagle_inspection.py \
  tests/test_speculative_method.py \
  tests/test_local_runner.py \
  tests/test_vram_memory_lifecycle.py -q

# 5. API web demo. Các bài cần Postgres chỉ chạy khi có hai biến này.
#    CHỈ dùng một Postgres dùng xong bỏ: bài kiểm thử xóa và tạo lại schema demo.
DEMO_TEST_DATABASE_URL=postgresql://postgres@127.0.0.1:<port>/demo_test DEMO_TEST_ALLOW_RESET=1 \
  PYTHONPATH=src:. pytest tests/test_api_*.py tests/test_demo_store.py -q

# 6. Frontend
cd web && npm test
```
