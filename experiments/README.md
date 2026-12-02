# experiments/ — Công cụ benchmark và evidence

Thư mục này chứa công cụ đo hiệu năng của FlexSDS, các workload đóng băng và evidence của đợt đo cuối (R6 v2, 01–02/12/2026). Công cụ, script và evidence của các mốc M1–M4 nằm trên nhánh `develop`.

## Chiến dịch benchmark nhiều GPU (`flexsds benchmark`)

| Module | Vai trò |
|---|---|
| `run_benchmark_campaign.py` | Điều phối chiến dịch: lập kế hoạch các ô (GPU × workload × làn × mức đồng thời), gửi lên Modal, theo dõi, kiểm định, tổng hợp và dừng. |
| `modal_benchmark_runner.py` | Ứng dụng Modal `flexsds-benchmark`: một container cho mỗi GPU, áp bản vá runtime vLLM rồi chạy phiên đo. |
| `bench_gpu_session.py` | Phiên đo trong container: khởi chạy lần lượt ba làn trên cùng card, chạy bộ đo và thu bằng chứng. |
| `benchmark_harness.py` | Bộ gửi tải: warm-up, các lần lặp và mức đồng thời; ghi TTFT, TPOT, số token, nội dung đầu ra và bộ đếm giải mã suy đoán của từng yêu cầu. |
| `aggregate_results.py` | Kiểm định và tổng hợp: trung vị, phân vị 95 của TPOT và TTFT, thông lượng, tỉ lệ chấp nhận, hệ số tăng tốc so với vanilla trong cùng hàng, cờ biến thiên. |
| `modal_lanes.py` | Cấu hình các làn (vanilla, static, adaptive), revision mô hình được ghim, bảng workload và nhu cầu phục vụ của từng workload. |
| `workload_adapter.py` | Đọc và kiểm tra gói workload đóng băng (mã băm, manifest, nhãn workload). |
| `bench_source.py` | Đóng gói đúng byte đã commit của mã và workload, không phụ thuộc kiểu xuống dòng của bản checkout. |
| `modal_vram_join.py` | Ghép mẫu VRAM do máy chủ ghi vào từng lần đo. |
| `vllm_runtime_patch.py` | Bản vá chuyển ngược PR #55708 cho vLLM 0.30.0 được ghim, giữ bộ đếm giải mã suy đoán của từng yêu cầu. |
| `lossless_verifier.py` | So đầu ra từng token giữa các làn. |

## Hồ sơ chi phí theo bước

| Module | Vai trò |
|---|---|
| `build_step_cost_profile.py` | Dựng hồ sơ `flexsds-step-v1` từ telemetry làn adaptive của một chiến dịch; các ô thiếu mẫu được ước lượng và đánh dấu. |
| `replay_r6_batch_k.py` | Thư viện phát lại lựa chọn `K` theo batch, được bộ dựng hồ sơ dùng. |

## Hỗ trợ runtime của chế độ thích ứng

| File | Vai trò |
|---|---|
| `protocol_b_boundary_observer.py`, `protocol_b_boundary_sources.py` | Observer chỉ đọc và nguồn vLLM được ghim, dùng bởi bộ lập lịch tùy biến và bản vá attention cho T4. |
| `scalar_vllm_source_manifest.json`, `m4_eagle_source_manifest.json`, `eagle_legacy_source_manifest.json` | Mã băm các tệp nguồn vLLM mà bộ thực thi lineage kiểm tra trước khi bật chế độ thích ứng; bắt buộc khi triển khai lên Modal. |
| `protocol_b.py`, `protocol_b_capture.py`, `m005_ab.py`, `m005_ab_observer.py`, `m005_ab_sources.py` | Công cụ chẩn đoán lossless và A/B attention của M2-03 và M005, giữ cho observer và kiểm thử; dữ liệu tham chiếu của chúng nằm trên `develop`. |

## OCR

| Module | Vai trò |
|---|---|
| `modal_ocr_lib.py` | Máy chủ OCR thư viện trên Modal (PaddleOCR phát hiện dòng, VietOCR nhận dạng) mà web console dùng. |

## Dữ liệu

| Thư mục | Nội dung |
|---|---|
| `configs/w1_v3`, `configs/w2_v2`, `configs/w3_v2` | Gói workload đóng băng W1, W2, W3 của sản phẩm. |
| `configs/canonical_questions_v1` | Bộ câu hỏi nghiệp vụ chuẩn của Node 2 trong web console. |
| `configs/workloads` | Nguồn câu hỏi dùng để dựng các gói W2 và W3. |
| `runs/flexsds_bench/flexsds-r6v2-*` | Dữ liệu thô của 14 chiến dịch R6 v2, mỗi chiến dịch chạy trên một card. |
| `results/flexsds_bench_flexsds-r6v2-*` | Bản tổng hợp và báo cáo của từng chiến dịch. |
| `results/m5_01_ocr_lib_choice.json` | Căn cứ chọn engine OCR thư viện. |
