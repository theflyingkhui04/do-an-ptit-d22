# Báo cáo benchmark đa GPU — flexsds-r6v2-a100-w1c1

- **Chế độ:** `fast` (concurrency `[1]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** A100
- **3 node (tác vụ):** W1_V3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU A100

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W1_V3 | 1 | vanilla | 11.82 | 83.1 | 1.000 | — | — | 70299.1 |
| W1_V3 | 1 | static | 7.42 | 132.2 | 1.593 | 0.414 | 2.116 | 70485.1 |
| W1_V3 | 1 | adaptive | 7.60 | 129.3 | 1.555 | 0.372 | 2.188 | 70485.1 |
