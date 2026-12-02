# Báo cáo benchmark đa GPU — flexsds-fast-t4-0112-w1c832

- **Chế độ:** `fast` (concurrency `[8, 32]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** T4
- **3 node (tác vụ):** W1_V3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU T4

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W1_V3 | 8 | vanilla | 68.57 | 105.3 | 1.000 | — | — | 13243.9 |
| W1_V3 | 8 | static | 72.78 | 101.2 | 0.942 | 0.413 | 2.116 | 13427.9 |
| W1_V3 | 8 | adaptive | 81.08 | 90.7 | 0.846 | 0.483 | 1.959 | 13427.9 |
| W1_V3 | 32 | vanilla | 168.49 | 135.1 | 1.000 | — | — | 13243.9 |
| W1_V3 | 32 | static | 183.05 | 127.5 | 0.920 | 0.414 | 2.116 | 13429.9 |
| W1_V3 | 32 | adaptive | 158.16 | 130.3 | 1.065 | 0.573 | 1.689 | 13427.9 |
