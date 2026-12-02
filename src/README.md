# src/ — Mã nguồn

| Package | Nội dung |
|---|---|
| `flexsds/` | Gói cài đặt `flexsds`: công cụ dòng lệnh và trình hướng dẫn (`cli/`), phần cứng, hồ sơ chi phí, hiệu chuẩn và preflight (`core/`), runner local, Modal và Colab (`server/`), client trò chuyện (`client/`), hồ sơ đo đóng gói sẵn (`profiles/`). |
| `server/` | Tích hợp với vLLM 0.30.0: bộ lập lịch tùy biến, bộ lập kế hoạch ngân sách cấp batch, hiệu chỉnh chi phí trực tuyến, sổ ghi và bộ thực thi lineage, bản vá attention theo hàng cho T4. |
| `proposer/` | Bộ điều khiển ngân sách nháp (ước lượng tỉ lệ chấp nhận, bảo vệ bộ nhớ, chọn `K` theo chi phí đo) và bộ chuyển phản hồi. |
| `pipeline/` | Pipeline hóa đơn: OCR, Node 1 trích xuất JSON, Node 2 Text-to-SQL, Node 3 báo cáo, lược đồ dữ liệu; xem [pipeline/README.md](pipeline/README.md). |
| `api/` | Backend FastAPI của web console; xem [api/README.md](api/README.md). |
| `benchmark/` | So sánh đầu ra giữa các làn (lossless). |

Mọi endpoint do `flexsds serve` tạo ra đều cần GPU đã hiệu chuẩn: tầng điều khiển chỉ ra quyết định từ hồ sơ chi phí đo, không có công thức chi phí dự phòng.
