# Báo cáo benchmark đa GPU — flexsds-r6v2-a10-c832

- **Chế độ:** `fast` (concurrency `[8, 32]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** A10
- **3 node (tác vụ):** W1_V3, W2, W3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU A10

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W1_V3 | 8 | vanilla | 19.23 | 362.7 | 1.000 | — | — | 19880.1 |
| W1_V3 | 8 | static | 17.13 | 425.7 | 1.123 | 0.414 | 2.116 | 20054.1 |
| W1_V3 | 8 | adaptive | 18.10 | 406.8 | 1.063 | 0.404 | 2.129 | 20054.1 |
| W1_V3 | 32 | vanilla | 26.92 | 743.6 | 1.000 | — | — | 19880.1 |
| W1_V3 | 32 | static | 47.41 | 517.6 | 0.568 | 0.414 | 2.116 | 20054.1 |
| W1_V3 | 32 | adaptive | 31.03 | 696.8 | 0.867 | 0.445 | 1.823 | 20054.1 |
| W2 | 8 | vanilla | 20.01 | 318.9 | 1.000 | — | — | 19916.1 |
| W2 | 8 | static | 17.07 | 374.1 | 1.172 | 0.267 | 1.801 | 20028.1 |
| W2 | 8 | adaptive | 17.42 | 375.2 | 1.148 | 0.274 | 1.786 | 20028.1 |
| W2 | 32 | vanilla | 28.48 | 629.2 | 1.000 | — | — | 19916.1 |
| W2 | 32 | static | 38.20 | 509.6 | 0.746 | 0.264 | 1.793 | 20108.1 |
| W2 | 32 | adaptive | 32.35 | 566.3 | 0.880 | 0.435 | 1.520 | 20108.1 |
| W3 | 8 | vanilla | 17.81 | 413.8 | 1.000 | — | — | 19872.1 |
| W3 | 8 | static | 11.78 | 606.8 | 1.512 | 0.263 | 1.789 | 19912.1 |
| W3 | 8 | adaptive | 11.82 | 594.6 | 1.506 | 0.259 | 1.794 | 19910.1 |
| W3 | 32 | vanilla | 17.30 | 1153.4 | 1.000 | — | — | 20022.1 |
| W3 | 32 | static | 26.70 | 908.2 | 0.648 | 0.262 | 1.785 | 20066.1 |
| W3 | 32 | adaptive | 20.13 | 1112.8 | 0.859 | 0.432 | 1.499 | 20060.1 |
