# Báo cáo benchmark đa GPU — flexsds-r6v2-t4-w23-c832

- **Chế độ:** `fast` (concurrency `[8, 32]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** T4
- **3 node (tác vụ):** W2, W3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU T4

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W2 | 8 | vanilla | 40.93 | 150.9 | 1.000 | — | — | 13293.4 |
| W2 | 8 | static | 44.92 | 142.5 | 0.911 | 0.268 | 1.804 | 13401.4 |
| W2 | 8 | adaptive | 41.94 | 151.0 | 0.976 | 0.420 | 1.551 | 13403.4 |
| W2 | 32 | vanilla | 83.73 | 213.6 | 1.000 | — | — | 13293.4 |
| W2 | 32 | static | 109.41 | 180.1 | 0.765 | 0.266 | 1.798 | 13483.4 |
| W2 | 32 | adaptive | 89.23 | 203.5 | 0.938 | 0.433 | 1.467 | 13405.4 |
| W3 | 8 | vanilla | 28.82 | 253.7 | 1.000 | — | — | 13249.4 |
| W3 | 8 | static | 30.68 | 235.2 | 0.939 | 0.262 | 1.786 | 13265.4 |
| W3 | 8 | adaptive | 28.16 | 257.3 | 1.023 | 0.411 | 1.505 | 13299.4 |
| W3 | 32 | vanilla | 49.44 | 489.0 | 1.000 | — | — | 13399.4 |
| W3 | 32 | static | 70.88 | 351.3 | 0.698 | 0.262 | 1.787 | 13421.4 |
| W3 | 32 | adaptive | 46.38 | 498.1 | 1.066 | 0.459 | 1.473 | 13449.4 |
