# Báo cáo benchmark đa GPU — flexsds-r6v2-a100-w23-c832

- **Chế độ:** `fast` (concurrency `[8, 32]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** A100
- **3 node (tác vụ):** W2, W3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU A100

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W2 | 8 | vanilla | 20.50 | 334.2 | 1.000 | — | — | 70207.1 |
| W2 | 8 | static | 13.76 | 483.0 | 1.490 | 0.263 | 1.789 | 70321.1 |
| W2 | 8 | adaptive | 14.48 | 449.2 | 1.415 | 0.258 | 1.780 | 70321.1 |
| W2 | 32 | vanilla | 24.43 | 909.0 | 1.000 | — | — | 70207.1 |
| W2 | 32 | static | 18.96 | 1059.2 | 1.288 | 0.265 | 1.795 | 70401.1 |
| W2 | 32 | adaptive | 19.18 | 1048.1 | 1.274 | 0.245 | 1.809 | 70477.1 |
| W3 | 8 | vanilla | 19.82 | 367.0 | 1.000 | — | — | 70163.1 |
| W3 | 8 | static | 13.22 | 521.1 | 1.499 | 0.264 | 1.792 | 70205.1 |
| W3 | 8 | adaptive | 13.47 | 515.4 | 1.471 | 0.259 | 1.805 | 70203.1 |
| W3 | 32 | vanilla | 20.46 | 1049.1 | 1.000 | — | — | 70311.1 |
| W3 | 32 | static | 14.41 | 1464.8 | 1.420 | 0.264 | 1.792 | 70359.1 |
| W3 | 32 | adaptive | 14.85 | 1407.1 | 1.378 | 0.248 | 1.809 | 70359.1 |
