# Báo cáo benchmark đa GPU — flexsds-r6v2-t4-w1c1

- **Chế độ:** `fast` (concurrency `[1]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** T4
- **3 node (tác vụ):** W1_V3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU T4

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W1_V3 | 1 | vanilla | 29.50 | 32.0 | 1.000 | — | — | 13384.8 |
| W1_V3 | 1 | static | 23.43 | 39.2 | 1.259 | 0.414 | 2.117 | 13564.8 |
| W1_V3 | 1 | adaptive | 23.90 | 38.4 | 1.234 | 0.421 | 2.045 | 13564.8 |
