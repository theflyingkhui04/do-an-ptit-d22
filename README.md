<div align="center">

<img src="https://raw.githubusercontent.com/theflyingkhui04/do-an-ptit-d22/main/logo/flexsds_banner.gif" alt="PTIT — FlexSDS" width="100%" />

# FlexSDS: Hardware-Adaptive EAGLE Speculative Decoding Serving Engine for LLMs

**Hệ thống phục vụ giải mã suy đoán EAGLE thích ứng theo phần cứng cho mô hình ngôn ngữ lớn**

Đồ án tốt nghiệp D22 · Học viện Công nghệ Bưu chính Viễn thông (PTIT)

<a href="https://flexsds.vercel.app"><img src="https://img.shields.io/badge/Trang%20ch%E1%BB%A7-flexsds.vercel.app-c8102e?style=for-the-badge&logo=vercel&logoColor=white" alt="Trang chủ flexsds.vercel.app" /></a>
<a href="https://pypi.org/project/flexsds/"><img src="https://img.shields.io/pypi/v/flexsds?style=for-the-badge&logo=pypi&logoColor=white&color=3775A9" alt="Phiên bản trên PyPI" /></a>
<a href="https://huggingface.co/duckhoi/qwen2.5-7b-eagle3.1-speculator"><img src="https://img.shields.io/badge/%C4%90%E1%BA%A7u%20nh%C3%A1p-EAGLE--3.1-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Đầu nháp EAGLE-3.1 trên Hugging Face" /></a>

<img src="https://img.shields.io/badge/Python-%E2%89%A5%203.9-3776AB?logo=python&logoColor=white" alt="Python ≥ 3.9" /> <img src="https://img.shields.io/badge/vLLM-0.30.0-30A2FF?logo=vllm&logoColor=white" alt="vLLM 0.30.0" /> <img src="https://img.shields.io/badge/Draft-EAGLE--3.1-6A4CE2?logo=huggingface&logoColor=white" alt="Draft EAGLE-3.1" /> <img src="https://img.shields.io/badge/Target-Qwen2.5--7B%20AWQ-615CED?logo=qwen&logoColor=white" alt="Target Qwen2.5-7B AWQ" /> <img src="https://img.shields.io/badge/NVIDIA%20CUDA-76B900?logo=nvidia&logoColor=white" alt="NVIDIA CUDA" /> <img src="https://img.shields.io/badge/Modal-62DE61?logo=modal&logoColor=black" alt="Modal" /> <img src="https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white" alt="pytest" />

<img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI" /> <img src="https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white" alt="PostgreSQL" /> <img src="https://img.shields.io/badge/Supabase-3FCF8E?logo=supabase&logoColor=black" alt="Supabase" /> <img src="https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white" alt="Next.js 16" /> <img src="https://img.shields.io/badge/React-19-20232A?logo=react&logoColor=white" alt="React 19" /> <img src="https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript&logoColor=white" alt="TypeScript 5" /> <img src="https://img.shields.io/badge/Tailwind%20CSS-4-06B6D4?logo=tailwindcss&logoColor=white" alt="Tailwind CSS 4" /> <img src="https://img.shields.io/badge/Vitest-6E9F18?logo=vitest&logoColor=white" alt="Vitest" /> <img src="https://img.shields.io/badge/PaddleOCR%20+%20VietOCR-0062B0?logo=paddlepaddle&logoColor=white" alt="PaddleOCR + VietOCR" /> <img src="https://img.shields.io/badge/Vercel-000000?logo=vercel&logoColor=white" alt="Vercel" /> <img src="https://img.shields.io/badge/Render-46E3B7?logo=render&logoColor=black" alt="Render" />

[Bài toán](#1-bài-toán-và-cách-flexsds-giải-quyết) · [Chức năng](#2-chức-năng-và-lệnh) · [Cài đặt](#3-cài-đặt) · [Kết quả benchmark](#4-kết-quả-benchmark) · [Đội ngũ](#5-đội-ngũ-thực-hiện) · [Bản quyền](#6-bản-quyền)

</div>

## 1. Bài toán và cách FlexSDS giải quyết

### Bài toán

Mô hình ngôn ngữ lớn sinh từng token một, và mỗi token cần một lượt tính của cả mô hình. Giải mã suy đoán (speculative decoding) rút ngắn thời gian này: một đầu nháp nhỏ đoán trước `K` token, rồi mô hình đích xác thực cả `K` token trong một lượt.

Cách làm này chỉ có lợi khi số token được chấp nhận đủ bù chi phí sinh nháp và xác thực. Điểm hòa vốn thay đổi theo GPU, số yêu cầu đồng thời và nội dung đang sinh, nên **một giá trị `K` cố định không phù hợp với mọi tình huống**. Trên NVIDIA A10, EAGLE với `K = 3` đạt 1,75 lần tốc độ của giải mã thường khi có 1 yêu cầu, nhưng chỉ còn 0,57 lần, tức là chậm hơn, khi có 32 yêu cầu (tác vụ trích xuất JSON).

### Cách FlexSDS giải quyết

FlexSDS chọn lại `K` (từ 0 đến 4) cho cả batch ở từng bước phục vụ, dựa trên chi phí đo được trên đúng GPU đang chạy.

| Bước | FlexSDS làm gì |
|---|---|
| **1. Đo chi phí** | Mỗi GPU có một hồ sơ: một bước phục vụ tốn bao lâu với từng `K` và từng kích thước batch. GPU chưa có hồ sơ thì không tạo được endpoint. |
| **2. Ước lượng tỉ lệ chấp nhận** | Theo dõi số token nháp được chấp nhận của từng yêu cầu; mỗi phản hồi được quy về đúng quyết định đã sinh ra chuỗi nháp đó. |
| **3. Chọn `K`** | Chọn `K` cho nhiều token đầu ra nhất trên một đơn vị thời gian. Nếu suy đoán không lợi thêm ít nhất 5%, chọn `K = 0`. |
| **4. Hiệu chỉnh khi chạy** | So thời gian bước đo được với hồ sơ và sửa lại chi phí, ví dụ khi ngữ cảnh dài làm bước chậm hơn bảng. |
| **5. Bảo vệ bộ nhớ** | Tạm dừng sinh nháp (`K = 0`) khi KV cache hoặc VRAM sắp cạn. |

Bộ điều khiển chạy bên trong vLLM 0.30.0 qua bộ lập lịch tùy biến, không sửa mô hình đích.

**Giới hạn:** `K = 0` ngừng sinh token nháp nhưng EAGLE vẫn phải tính để đồng bộ KV cache, nên một bước `K = 0` vẫn tốn hơn một bước giải mã thường. Vì vậy FlexSDS chưa nhanh bằng giải mã thường ở mọi mức tải cao (xem mục 4).

## 2. Chức năng và lệnh

### Dòng lệnh `flexsds`

Gõ `flexsds` để mở menu tương tác, hoặc dùng trực tiếp:

| Lệnh | Chức năng |
|---|---|
| `flexsds detect` | Nhận diện GPU, kiến trúc và VRAM trên máy |
| `flexsds inspect <model>` | Nhận diện phương pháp suy đoán của một checkpoint (EAGLE-1/2/3/3.1, draft model) |
| `flexsds profile` | Tra hồ sơ chi phí của GPU; thêm `--measure` để hiệu chuẩn GPU mới |
| `flexsds serve` | Tạo endpoint tương thích OpenAI trên Modal hoặc GPU cục bộ; hỗ trợ xuất notebook Colab |
| `flexsds chat` | Trò chuyện với endpoint ngay trên terminal |
| `flexsds monitor` | Theo dõi telemetry khi đang phục vụ |
| `flexsds benchmark` | Lập kế hoạch, chạy, kiểm định và tổng hợp chiến dịch đo nhiều GPU |
| `flexsds stop` | Dừng máy chủ cục bộ chạy nền |
| `flexsds auth`, `flexsds clear modal` | Quản lý token Modal, Hugging Face, Cloudflare |

Ba cách chạy của `flexsds serve`:

| Cách chạy | Cờ | Ý nghĩa |
|---|---|---|
| **Adaptive** | mặc định | EAGLE với `K` chọn theo chi phí đo |
| **Static** | `--no-adaptive --static-k 3` | EAGLE với `K` cố định |
| **Vanilla** | `--vanilla` | Chỉ mô hình đích, không suy đoán |

Danh mục đầy đủ các cờ: [`logs/knowledge/project_commands_reference.md`](https://github.com/theflyingkhui04/do-an-ptit-d22/blob/main/logs/knowledge/project_commands_reference.md).

### Web console

[flexsds-benchmark.vercel.app](https://flexsds-benchmark.vercel.app) minh họa engine trên bài toán hóa đơn tiếng Việt và so sánh các endpoint cạnh nhau:

| Trang | Chức năng |
|---|---|
| **Node 1** | Ảnh hóa đơn → OCR → JSON, đối chiếu từng trường giữa các endpoint, lưu vào cơ sở dữ liệu |
| **Node 2** | Câu hỏi tiếng Việt → câu lệnh SQL đã kiểm tra → kết quả |
| **Node 3** | Báo cáo và biểu đồ từ dữ liệu hóa đơn, có số liệu gốc để đối chiếu |
| **Đo hiệu năng** | Đo trực tiếp các endpoint theo nhiều mức tải, xem lịch sử và số đo chính thức |
| **Endpoint** | Thêm, sửa và nhập endpoint từ `serving_config.json` của CLI |

### Trợ lý FlexSDS

Skill cho trợ lý lập trình, giúp chọn cấu hình, dựng lệnh và chẩn đoán lỗi CLI:

```bash
npx skills add theflyingkhui04/do-an-ptit-d22 --skill flexsds-assistant --agent antigravity
```

## 3. Cài đặt

### Cài từ PyPI

Yêu cầu Python 3.9 trở lên.

```bash
pip install -U flexsds
flexsds --version
```

### Cài từ mã nguồn

```bash
git clone https://github.com/theflyingkhui04/do-an-ptit-d22.git
cd do-an-ptit-d22
pip install -e .
```

### Phục vụ trên Modal

Máy của bạn không cần GPU. Cần tài khoản [Modal](https://modal.com) và `modal >= 1.6.4`; chạy endpoint có tốn phí GPU.

```bash
pip install "modal>=1.6.4"
flexsds auth login --provider modal

# Xem trước cấu hình, không tốn GPU
flexsds serve --backend modal --gpu A10 --dry-run \
  --target Qwen/Qwen2.5-7B-Instruct-AWQ \
  --draft duckhoi/qwen2.5-7b-eagle3.1-speculator

# Tạo endpoint lâu dài (bỏ --deploy để chạy thử, Ctrl-C để dừng)
flexsds serve --backend modal --gpu A10 --deploy \
  --target Qwen/Qwen2.5-7B-Instruct-AWQ \
  --draft duckhoi/qwen2.5-7b-eagle3.1-speculator
```

Chờ dòng `Inference verified`: endpoint đã trả lời một yêu cầu thật.

| GPU (`--gpu`) | VRAM | Hồ sơ chi phí đi kèm |
|---|---:|---|
| `T4` | 16 GB | Đo từ chiến dịch benchmark |
| `A10` *(mặc định)* | 24 GB | Đo từ chiến dịch benchmark |
| `L40S` | 48 GB | Hồ sơ khởi đầu, dựng từ hiệu chuẩn thành phần |
| `A100` (80 GB) | 80 GB | Đo từ chiến dịch benchmark (A100-SXM4) |

Trên T4, giới hạn mặc định vượt ước lượng VRAM nên lệnh bị chặn; hạ `--max-model-len` và `--max-num-seqs`, hoặc thêm `--allow-oom-risk`.

### Phục vụ trên GPU cục bộ

Cần Linux, GPU NVIDIA có CUDA và vLLM 0.30.0. GPU chưa có hồ sơ thì hiệu chuẩn một lần trước khi phục vụ:

```bash
flexsds profile --measure
flexsds serve --backend local \
  --target Qwen/Qwen2.5-7B-Instruct-AWQ \
  --draft duckhoi/qwen2.5-7b-eagle3.1-speculator
```

### Web console và API

Xem [`src/api/README.md`](https://github.com/theflyingkhui04/do-an-ptit-d22/blob/main/src/api/README.md) và [`web/README.md`](https://github.com/theflyingkhui04/do-an-ptit-d22/blob/main/web/README.md).

<details>
<summary>Cấu trúc repo và nhánh</summary>

```text
src/flexsds/      CLI, hồ sơ phần cứng, hiệu chuẩn, máy chủ local/Modal/Colab, benchmark
src/server/       Bộ lập lịch, bộ lập kế hoạch ngân sách, hiệu chỉnh chi phí cho vLLM
src/proposer/     Bộ điều khiển ngân sách nháp
src/pipeline/     Pipeline hóa đơn (OCR, trích xuất, SQL, báo cáo)
src/api/          API của web console (FastAPI)
web/              Web console (Next.js)
experiments/      Công cụ benchmark, workload đóng băng và kết quả đo
tests/            Kiểm thử tự động
docs/             Tài liệu đồ án, thiết kế, hướng dẫn và biểu đồ
```

| Nhánh | Nội dung |
|---|---|
| `main` | Bản phát hành |
| `prod` | Bản chuẩn bị phát hành |
| `develop` | Toàn bộ lịch sử phát triển, kể cả công cụ và kết quả của các mốc M1–M4 |

</details>

## 4. Kết quả benchmark

Đợt đo cuối (01–02/12/2026) so ba cách chạy trên **cùng một card cho mỗi hàng**: giải mã thường (vanilla), EAGLE-3.1 với `K = 3` cố định và FlexSDS. Mô hình đích là Qwen2.5-7B-Instruct-AWQ. Cả 81/81 ô đo đều hợp lệ; mỗi ô có 3 yêu cầu làm nóng và 5 lần lặp × 32 yêu cầu.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/theflyingkhui04/do-an-ptit-d22/main/docs/images/benchmark-speedup-dark.svg" />
  <img src="https://raw.githubusercontent.com/theflyingkhui04/do-an-ptit-d22/main/docs/images/benchmark-speedup-light.svg" alt="Tốc độ sinh token của K = 3 cố định và FlexSDS so với vanilla, trên T4, A10 và A100, với ba tác vụ và 1, 8, 32 yêu cầu đồng thời" width="100%" />
</picture>

- **Khi có 1 yêu cầu,** FlexSDS đạt 1,23–1,68 lần tốc độ của vanilla trên cả ba GPU.
- **Khi tải cao làm `K = 3` chậm hơn vanilla** (9/27 hàng, trên T4 và A10), FlexSDS nhanh hơn `K = 3` ở 8 hàng, từ 7,1% đến 52,8%.
- **Ở 19 hàng còn lại,** FlexSDS chậm hơn `K = 3` không quá 7,2%. Trên A100, `K = 3` cố định đã có lợi ở mọi mức tải và nhanh hơn FlexSDS một chút.
- **FlexSDS vẫn chậm hơn vanilla ở 6/27 hàng** (0,86–0,98 lần): T4 với W1 và W2 khi có 8 yêu cầu, W2 khi có 32 yêu cầu, và A10 khi có 32 yêu cầu.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/theflyingkhui04/do-an-ptit-d22/main/docs/images/benchmark-throughput-dark.svg" />
  <img src="https://raw.githubusercontent.com/theflyingkhui04/do-an-ptit-d22/main/docs/images/benchmark-throughput-light.svg" alt="Thông lượng token mỗi giây của vanilla, K = 3 cố định và FlexSDS khi có 32 yêu cầu đồng thời" width="100%" />
</picture>

<details>
<summary>Bảng số liệu của 27 hàng đo</summary>

TPOT p50 là thời gian sinh mỗi token (ms), càng thấp càng tốt.

| GPU | Tác vụ | Yêu cầu đồng thời | TPOT vanilla (ms) | TPOT K = 3 (ms) | TPOT FlexSDS (ms) | K = 3 so với vanilla | FlexSDS so với vanilla |
|---|---|---:|---:|---:|---:|---:|---:|
| T4 | W1 | 1 | 29,50 | 23,43 | 23,90 | 1,26× | 1,23× |
| T4 | W1 | 8 | 61,50 | 65,31 | 66,32 | 0,94× | 0,93× |
| T4 | W1 | 32 | 149,39 | 164,27 | 126,11 | 0,91× | 1,18× |
| T4 | W2 | 1 | 27,01 | 18,91 | 20,19 | 1,43× | 1,34× |
| T4 | W2 | 8 | 40,93 | 44,92 | 41,94 | 0,91× | 0,98× |
| T4 | W2 | 32 | 83,73 | 109,41 | 89,23 | 0,77× | 0,94× |
| T4 | W3 | 1 | 26,49 | 19,18 | 20,11 | 1,38× | 1,32× |
| T4 | W3 | 8 | 28,82 | 30,68 | 28,16 | 0,94× | 1,02× |
| T4 | W3 | 32 | 49,44 | 70,88 | 46,38 | 0,70× | 1,07× |
| A10 | W1 | 1 | 16,30 | 9,33 | 9,71 | 1,75× | 1,68× |
| A10 | W1 | 8 | 19,23 | 17,13 | 18,10 | 1,12× | 1,06× |
| A10 | W1 | 32 | 26,92 | 47,41 | 31,03 | 0,57× | 0,87× |
| A10 | W2 | 1 | 16,39 | 11,14 | 11,43 | 1,47× | 1,43× |
| A10 | W2 | 8 | 20,01 | 17,07 | 17,42 | 1,17× | 1,15× |
| A10 | W2 | 32 | 28,48 | 38,20 | 32,35 | 0,75× | 0,88× |
| A10 | W3 | 1 | 16,42 | 10,89 | 11,08 | 1,51× | 1,48× |
| A10 | W3 | 8 | 17,81 | 11,78 | 11,82 | 1,51× | 1,51× |
| A10 | W3 | 32 | 17,30 | 26,70 | 20,13 | 0,65× | 0,86× |
| A100-SXM4-80GB | W1 | 1 | 11,82 | 7,42 | 7,60 | 1,59× | 1,55× |
| A100-SXM4-80GB | W1 | 8 | 24,48 | 14,85 | 15,08 | 1,65× | 1,62× |
| A100-SXM4-80GB | W1 | 32 | 27,95 | 19,13 | 20,11 | 1,46× | 1,39× |
| A100-SXM4-80GB | W2 | 1 | 19,55 | 12,87 | 13,87 | 1,52× | 1,41× |
| A100-SXM4-80GB | W2 | 8 | 20,50 | 13,76 | 14,48 | 1,49× | 1,42× |
| A100-SXM4-80GB | W2 | 32 | 24,43 | 18,96 | 19,18 | 1,29× | 1,27× |
| A100-SXM4-80GB | W3 | 1 | 23,65 | 15,17 | 15,22 | 1,56× | 1,55× |
| A100-SXM4-80GB | W3 | 8 | 19,82 | 13,22 | 13,47 | 1,50× | 1,47× |
| A100-SXM4-80GB | W3 | 32 | 20,46 | 14,41 | 14,85 | 1,42× | 1,38× |

</details>

| Tác vụ | Nội dung | Dữ liệu |
|---|---|---|
| **W1** | Trích xuất hóa đơn MC-OCR thành JSON | `experiments/configs/w1_v3` |
| **W2** | Sinh truy vấn SQL từ câu hỏi tiếng Việt | `experiments/configs/w2_v2` |
| **W3** | Viết báo cáo phân tích | `experiments/configs/w3_v2` |

Dữ liệu thô: `experiments/runs/flexsds_bench/flexsds-r6v2-*`; tổng hợp: `experiments/results/flexsds_bench_flexsds-r6v2-*`. Biểu đồ và bảng dựng lại bằng `python scripts/build_readme_charts.py --table`.

Kết quả gắn với cặp mô hình, GPU và workload đã đo, không phải mức tăng tốc cố định cho mọi trường hợp.

## 5. Đội ngũ thực hiện

Nhóm làm việc theo mô hình ghép cặp luân phiên 70/30: mỗi thành viên chủ trì 70% mảng chính và đồng hành 30% ở các mảng còn lại.

| Thành viên | Vai trò | Mảng chính |
|---|---|---|
| **Cấn Đức Khôi** ([@theflyingkhui04](https://github.com/theflyingkhui04)) | Nhóm trưởng | AI Systems & Core-Engine: thuật toán và bộ lập lịch vLLM |
| **Bùi Đức Đại** | Thành viên | MLOps & Infrastructure: benchmark và telemetry GPU |
| **Nguyễn Thế Dương** | Thành viên | AI Application & Data: pipeline hóa đơn MC-OCR và web console |

**Giảng viên hướng dẫn:** TS. Nguyễn Xuân Đức

## 6. Bản quyền

© 2026 Cấn Đức Khôi, Bùi Đức Đại, Nguyễn Thế Dương. Dự án được thực hiện cho đồ án tốt nghiệp đại học tại **Học viện Công nghệ Bưu chính Viễn thông (PTIT)**, niên khóa 2022–2026.

Mã nguồn được phát hành theo giấy phép mã nguồn mở [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). vLLM, Qwen2.5, EAGLE, bộ dữ liệu MC-OCR và các thư viện khác giữ giấy phép riêng của chúng.
