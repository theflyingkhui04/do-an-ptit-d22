# Báo cáo benchmark đa GPU — flexsds-r6v2-a100-w1c832

- **Chế độ:** `fast` (concurrency `[8, 32]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** A100
- **3 node (tác vụ):** W1_V3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU A100

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W1_V3 | 8 | vanilla | 24.48 | 291.8 | 1.000 | — | — | 70171.1 |
| W1_V3 | 8 | static | 14.85 | 475.8 | 1.649 | 0.413 | 2.114 | 70347.1 |
| W1_V3 | 8 | adaptive | 15.08 | 467.5 | 1.623 | 0.386 | 2.163 | 70347.1 |
| W1_V3 | 32 | vanilla | 27.95 | 720.1 | 1.000 | — | — | 70171.1 |
| W1_V3 | 32 | static | 19.13 | 1079.2 | 1.461 | 0.414 | 2.115 | 70349.1 |
| W1_V3 | 32 | adaptive | 20.11 | 1058.4 | 1.390 | 0.353 | 2.240 | 70349.1 |
