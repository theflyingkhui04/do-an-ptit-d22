# Báo cáo benchmark đa GPU — flexsds-r6v2-t4-w1c832

- **Chế độ:** `fast` (concurrency `[8, 32]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** T4
- **3 node (tác vụ):** W1_V3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU T4

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W1_V3 | 8 | vanilla | 61.50 | 118.5 | 1.000 | — | — | 13243.6 |
| W1_V3 | 8 | static | 65.31 | 113.4 | 0.942 | 0.413 | 2.116 | 13427.6 |
| W1_V3 | 8 | adaptive | 66.32 | 109.4 | 0.927 | 0.472 | 1.889 | 13427.6 |
| W1_V3 | 32 | vanilla | 149.39 | 153.4 | 1.000 | — | — | 13243.6 |
| W1_V3 | 32 | static | 164.27 | 143.4 | 0.909 | 0.414 | 2.117 | 13429.6 |
| W1_V3 | 32 | adaptive | 126.11 | 170.1 | 1.185 | 0.590 | 1.568 | 13427.6 |
