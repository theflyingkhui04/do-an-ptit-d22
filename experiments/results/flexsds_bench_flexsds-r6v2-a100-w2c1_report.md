# Báo cáo benchmark đa GPU — flexsds-r6v2-a100-w2c1

- **Chế độ:** `fast` (concurrency `[1]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** A100
- **3 node (tác vụ):** W2
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU A100

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W2 | 1 | vanilla | 19.55 | 50.1 | 1.000 | — | — | 69931.1 |
| W2 | 1 | static | 12.87 | 74.6 | 1.519 | 0.270 | 1.811 | 69969.1 |
| W2 | 1 | adaptive | 13.87 | 70.0 | 1.409 | 0.240 | 1.799 | 69971.1 |
