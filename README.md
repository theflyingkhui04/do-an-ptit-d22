<div align="center">

<img src="logo/flexsds_banner.gif" alt="PTIT — FlexSDS" width="100%" />

# FlexSDS: Hardware-Adaptive EAGLE Speculative Decoding Serving Engine for LLMs

**Hệ thống phục vụ giải mã suy đoán EAGLE thích ứng theo phần cứng cho mô hình ngôn ngữ lớn**

Đồ án tốt nghiệp D22 · Học viện Công nghệ Bưu chính Viễn thông (PTIT)

</div>

## 1. Mục tiêu đề tài

FlexSDS nghiên cứu và xây dựng serving engine kết hợp **EAGLE speculative decoding** với bộ điều khiển **Hardware-Adaptive**. Bộ điều khiển sử dụng chi phí nháp/xác thực đo trên GPU, tỷ lệ chấp nhận token và tình trạng bộ nhớ để lựa chọn ngân sách speculative token `K` phù hợp khi phục vụ LLM.

Bài toán trọng tâm là giảm độ trễ decode và hạn chế negative speedup khi workload, batch hoặc phần cứng thay đổi. Giải mã thường (vanilla) và EAGLE với ngân sách nháp cố định được dùng làm đối chứng. Ứng dụng hóa đơn tiếng Việt cung cấp workload để đánh giá engine.

**Hardware-Adaptive EAGLE là mục tiêu chính của sản phẩm.** Ở mỗi bước lập lịch, bộ điều khiển chọn một ngân sách `K` (0–4) cho cả batch từ hồ sơ chi phí đo trên đúng GPU đang chạy, và áp ngân sách đó vào vLLM 0.30.0 qua bộ lập lịch tùy biến; phản hồi xác thực được quy về đúng quyết định đã sinh ra chuỗi nháp.

## 2. Trạng thái triển khai

| Thành phần | Trạng thái |
|---|---|
| Phục vụ EAGLE qua CLI | `flexsds serve` triển khai lên Modal hoặc GPU cục bộ; chỉ báo `Inference verified` khi `/health`, `/v1/models` và một completion thật đều trả về. |
| Hardware-Adaptive EAGLE | Chọn một `K` cho cả batch theo chi phí đo, ước lượng tỉ lệ chấp nhận hình học có chiết khấu, hiệu chỉnh chi phí trực tuyến theo thời gian bước đo được, bảo vệ bộ nhớ khi KV cache hoặc VRAM sắp cạn. |
| Hồ sơ chi phí | Đóng gói sẵn hồ sơ đo theo bước phục vụ cho NVIDIA T4, A10 và A100-SXM4-80GB, cùng hồ sơ khởi tạo cho L40S. GPU khác được hiệu chuẩn bằng `flexsds profile --benchmark`. |
| GPU chưa hiệu chuẩn | Không tạo endpoint nào, kể cả `--no-adaptive` và `--vanilla`; FlexSDS không dùng công thức chi phí dự phòng. |
| Benchmark | `flexsds benchmark` chạy ba làn × ba workload × các mức đồng thời trên Modal, mỗi hàng trên một card, rồi kiểm định và tổng hợp. |
| Tree-adaptive | Ngoài phạm vi: vLLM 0.30.0 chỉ nhận một `K` vô hướng cho cả batch. |

Đợt đo cuối (01–02/12/2026; NVIDIA T4, A10 và A100-SXM4-80GB; 3 workload × 3 mức đồng thời; 81/81 ô hợp lệ): ở 8/27 hàng, toàn bộ thuộc nhóm tải cao mà EAGLE `K=3` cố định chậm hơn vanilla (A10 với 32 yêu cầu, T4 với 8 và 32 yêu cầu), làn adaptive nhanh hơn `K=3` từ 7,1% đến 52,8% (0,86–1,18× so với vanilla); ở 19 hàng còn lại nó chậm hơn `K=3` không quá 7,2%. Trên A100, EAGLE có lợi ở mọi mức tải (1,29–1,65× với `K=3`). Số liệu: `experiments/results/flexsds_bench_flexsds-r6v2-*`.

`K=0` ngừng sinh token nháp nhưng EAGLE vẫn forward để đồng bộ KV cache, nên một bước `K=0` vẫn tốn hơn một bước vanilla; làn adaptive vì vậy chưa nhanh bằng vanilla ở mọi tải cao.

**Lossless** đề cập đến tính đúng đắn/phân phối đầu ra của speculative decoding. Nó không đồng nghĩa với bảo đảm speedup ≥1, tránh OOM tuyệt đối hoặc đạt một mức tăng tốc cố định trên mọi workload. Kết luận hiệu năng phải gắn với cấu hình và bằng chứng đo cụ thể.

## 3. Cài đặt và chạy thử

```bash
git clone https://github.com/theflyingkhui04/do-an-ptit-d22.git
cd do-an-ptit-d22
pip install -e .
flexsds
```

Package CLI không tự cài GPU runtime. Local serving/calibration cần CUDA và vLLM 0.30.0 trong môi trường chạy. Modal cần Modal CLI và credentials đã cấu hình; image GPU được khai báo trong source.

### Chạy Hardware-Adaptive EAGLE trên Modal A10

```bash
flexsds serve --backend modal --gpu A10 \
  --target Qwen/Qwen2.5-7B-Instruct-AWQ \
  --draft duckhoi/qwen2.5-7b-eagle3.1-speculator
```

Mọi chế độ phục vụ (adaptive, `--no-adaptive` là EAGLE với `K` cố định, mặc định 4 và chỉnh bằng `--static-k`, và `--vanilla`) chỉ chạy trên GPU đã có hồ sơ chi phí đo cho đúng cặp mô hình; nếu chưa có, CLI dừng và hướng dẫn hiệu chuẩn. Chờ `Inference verified` để xác nhận completion trả về. Development dùng `modal serve`: giữ terminal mở; Ctrl-C dừng app. Thêm `--deploy` để dùng persistent deployment.

### Hiệu chuẩn GPU trên Modal

```bash
flexsds profile --benchmark --backend modal --gpu A10 \
  --target Qwen/Qwen2.5-7B-Instruct-AWQ \
  --draft duckhoi/qwen2.5-7b-eagle3.1-speculator
```

Calibration cấp GPU thật, load model, chạy warmup và đo nhiều lần; có thể mất nhiều phút và sử dụng tài nguyên Modal. Lệnh đo chi phí thành phần (lượt xác thực của mô hình đích và lượt đề xuất của EAGLE, ở eager mode) rồi lưu một hồ sơ khởi tạo vào `~/.flexsds/profiles/`, trong đó mọi ô được đánh dấu là ước lượng; khi phục vụ, bộ điều khiển hiệu chỉnh bảng theo thời gian bước đo được. Hồ sơ đóng gói sẵn được dựng từ thời gian bước phục vụ thật của các chiến dịch benchmark. Hồ sơ tạo bằng công thức không được chấp nhận; CLI pin model revisions theo profile.

Hướng dẫn và giới hạn: [runbook CLI/Modal](docs/runbooks/flexsds-cli-modal-calibration.md).

## 4. Thiết kế đánh giá

| Lane | Vai trò |
|---|---|
| `vanilla` | Mô hình đích giải mã tuần tự, làm baseline. |
| `static` | EAGLE-3.1 với ngân sách nháp cố định `K=3`. |
| `adaptive` | EAGLE-3.1 với bộ điều khiển Hardware-Adaptive (`K` từ 0 đến 4 theo chi phí đo). |

Ba lane chạy với cùng tùy chọn thực thi (eager, lập lịch bất đồng bộ, tắt prefix caching) và trên cùng một card. Kết quả ghi rõ target/draft revision, GPU, `K`, mức đồng thời, workload và phiên bản runtime.

Chỉ số đánh giá gồm TTFT, TPOT, throughput, acceptance rate, VRAM và speedup so với vanilla. Phân biệt timing tại worker với timing tại client; không diễn giải khoảng cách giữa các SSE chunk thành TPOT của engine.

## 5. Ứng dụng thực nghiệm: hóa đơn tiếng Việt

Pipeline hóa đơn cung cấp ba workload đóng băng để đánh giá engine: W1 trích xuất hóa đơn MC-OCR thành JSON (`experiments/configs/w1_v3`), W2 sinh truy vấn SQL (`w2_v2`) và W3 viết phân tích nghiệp vụ (`w3_v2`). Đây là ứng dụng minh họa cho serving engine; acceptance rate và speedup được đo theo từng chiến dịch, không mặc định theo loại tác vụ.

## 6. Cấu trúc repo và nhánh

```text
src/flexsds/      CLI, hồ sơ phần cứng, hiệu chuẩn, preflight, runner local/Modal/Colab, benchmark
src/server/       Bộ lập lịch tùy biến, bộ lập kế hoạch ngân sách, hiệu chỉnh chi phí, lineage executor cho vLLM
src/proposer/     Bộ điều khiển ngân sách nháp
src/pipeline/     Pipeline hóa đơn (OCR, trích xuất, SQL, báo cáo)
src/api/          API của web console (FastAPI)
src/benchmark/    So sánh đầu ra giữa các lane (lossless)
web/              Web console (Next.js)
experiments/      Công cụ benchmark, workload đóng băng và evidence R6 v2
data/processed/   Devset MC-OCR dùng cho workload
notebooks/        Server Colab
tests/            Kiểm thử tự động và fixture
docs/             Quyển đồ án, thiết kế và runbook
logs/             Nhật ký của nhóm
```

| Nhánh | Nội dung |
|---|---|
| `develop` | Toàn bộ lịch sử phát triển, kể cả công cụ, script và evidence của các mốc M1–M4. |
| `prod` | Bản xem trước của bản phát hành: chỉ giữ sản phẩm cuối, công cụ đang dùng và evidence R6 v2. |
| `main` | Bản phát hành. |

Evidence của đợt đo cuối nằm ở `experiments/runs/flexsds_bench/flexsds-r6v2-*` (dữ liệu thô) và `experiments/results/flexsds_bench_flexsds-r6v2-*` (tổng hợp). Quy tắc của sản phẩm: mọi endpoint đều cần GPU đã hiệu chuẩn.

- [Bản đồ tài liệu](docs/README.md)
- [Giới thiệu và câu hỏi nghiên cứu](docs/01-gioi-thieu.md)
- [Đặc tả mục tiêu sản phẩm](docs/09-dac-ta-san-pham-flexsds.md)

## 7. Đội ngũ thực hiện

Nhóm áp dụng mô hình **Ghép cặp Luân phiên 70/30 (Pair-Rotation System)**: Mỗi thành viên chủ trì (Lead) 70% mảng chuyên môn cốt lõi, đồng thời luân phiên đồng hành (Partner) 30% ở các mảng còn lại:

| Chuyên môn cốt lõi (Lead 70%) | Thành viên thực hiện | Vai trò trong dự án |
| :--- | :--- | :--- |
| **AI Systems & Core-Engine** | **Cấn Đức Khôi** ([@theflyingkhui04](https://github.com/theflyingkhui04)) | Lead Architecture & Core vLLM Scheduler |
| **MLOps & Infrastructure** | **Bùi Đức Đại** | Lead Benchmark Harness & GPU Telemetry |
| **AI Application & Data** | **Dương Nguyễn Thế** | Lead Pipeline MC-OCR & Invoices Analytics |
| **Giảng viên hướng dẫn** | *(Cập nhật theo quyết định của khoa)* | Cố vấn khoa học & Giám sát chất lượng |

---

## 8. Bản quyền

Dự án được phát triển phục vụ đồ án tốt nghiệp đại học tại **Học viện Công nghệ Bưu chính Viễn thông (PTIT)**, niên khóa 2022–2026. Mã nguồn được phát hành theo giấy phép mã nguồn mở Apache 2.0.
