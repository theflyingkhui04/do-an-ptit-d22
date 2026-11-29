# Báo cáo benchmark đa GPU — flexsds-fast-a100-2711b

- **Chế độ:** `fast` (concurrency `[1, 8, 32]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** A100
- **3 node (tác vụ):** W1_V3, W2, W3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.
- **Quy tắc card (one card per row):** các hàng đo lại trong `flexsds-fast-a100-rows-2911` thay cho cùng hàng của `flexsds-fast-a100-2711b`; mọi làn của một hàng chạy trên một card:
  - A100 W1_V3 c1: campaign `flexsds-fast-a100-2711b`, card `GPU-425e7cda-c308-68ab-7a05-d66cb8150e79`
  - A100 W1_V3 c32: campaign `flexsds-fast-a100-2711b`, card `GPU-425e7cda-c308-68ab-7a05-d66cb8150e79`
  - A100 W1_V3 c8: campaign `flexsds-fast-a100-rows-2911`, card `GPU-aab08630-b0d3-1ced-2dbd-e2ba2b1715f7`
  - A100 W2 c1: campaign `flexsds-fast-a100-2711b`, card `GPU-425e7cda-c308-68ab-7a05-d66cb8150e79`
  - A100 W2 c32: campaign `flexsds-fast-a100-2711b`, card `GPU-425e7cda-c308-68ab-7a05-d66cb8150e79`
  - A100 W2 c8: campaign `flexsds-fast-a100-2711b`, card `GPU-425e7cda-c308-68ab-7a05-d66cb8150e79`
  - A100 W3 c1: campaign `flexsds-fast-a100-2711b`, card `GPU-425e7cda-c308-68ab-7a05-d66cb8150e79`
  - A100 W3 c32: campaign `flexsds-fast-a100-2711b`, card `GPU-425e7cda-c308-68ab-7a05-d66cb8150e79`
  - A100 W3 c8: campaign `flexsds-fast-a100-rows-2911`, card `GPU-aab08630-b0d3-1ced-2dbd-e2ba2b1715f7`

## GPU A100

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W1_V3 | 1 | vanilla | 19.96 | 49.6 | 1.000 | — | — | 70299.1 |
| W1_V3 | 1 | static | 11.01 | 89.8 | 1.814 | 0.414 | 2.116 | 70485.1 |
| W1_V3 | 1 | adaptive | 11.47 | 85.8 | 1.740 | 0.368 | 2.221 | 70485.1 |
| W1_V3 | 8 | vanilla | 21.60 | 330.9 | 1.000 | — | — | 70171.3 |
| W1_V3 | 8 | static | 12.57 | 556.7 | 1.718 | 0.413 | 2.115 | 70347.3 |
| W1_V3 | 8 | adaptive | 13.80 | 511.1 | 1.565 | 0.353 | 2.241 | 70347.3 |
| W1_V3 | 32 | vanilla | 24.30 | 824.1 | 1.000 | — | — | 70299.1 |
| W1_V3 | 32 | static | 15.89 | 1304.5 | 1.529 | 0.414 | 2.116 | 70487.1 |
| W1_V3 | 32 | adaptive | 19.49 | 1088.6 | 1.247 | 0.422 | 2.036 | 70487.1 |
| W2 | 1 | vanilla | 18.68 | 52.6 | 1.000 | — | — | 69931.1 |
| W2 | 1 | static | 12.38 | 77.1 | 1.509 | 0.270 | 1.811 | 69969.1 |
| W2 | 1 | adaptive | 13.77 | 68.8 | 1.356 | 0.259 | 1.803 | 69971.1 |
| W2 | 8 | vanilla | 19.61 | 345.8 | 1.000 | — | — | 70207.1 |
| W2 | 8 | static | 13.34 | 501.7 | 1.470 | 0.261 | 1.782 | 70321.1 |
| W2 | 8 | adaptive | 15.59 | 436.9 | 1.258 | 0.212 | 1.836 | 70321.1 |
| W2 | 32 | vanilla | 24.39 | 913.0 | 1.000 | — | — | 70207.1 |
| W2 | 32 | static | 17.67 | 1165.5 | 1.380 | 0.265 | 1.796 | 70401.1 |
| W2 | 32 | adaptive | 21.16 | 993.2 | 1.153 | 0.352 | 1.605 | 70401.1 |
| W3 | 1 | vanilla | 18.89 | 52.7 | 1.000 | — | — | 69931.1 |
| W3 | 1 | static | 12.78 | 76.9 | 1.477 | 0.259 | 1.777 | 69969.1 |
| W3 | 1 | adaptive | 13.55 | 72.1 | 1.394 | 0.253 | 1.777 | 69971.1 |
| W3 | 8 | vanilla | 19.73 | 364.1 | 1.000 | — | — | 70163.3 |
| W3 | 8 | static | 12.69 | 544.1 | 1.555 | 0.264 | 1.791 | 70205.3 |
| W3 | 8 | adaptive | 14.43 | 495.8 | 1.368 | 0.214 | 1.840 | 70203.3 |
| W3 | 32 | vanilla | 20.40 | 1052.3 | 1.000 | — | — | 70441.1 |
| W3 | 32 | static | 14.52 | 1486.5 | 1.405 | 0.266 | 1.799 | 70359.1 |
| W3 | 32 | adaptive | 17.89 | 1185.8 | 1.140 | 0.374 | 1.553 | 70359.1 |
