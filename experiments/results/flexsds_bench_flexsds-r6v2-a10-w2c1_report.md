# Báo cáo benchmark đa GPU — flexsds-r6v2-a10-w2c1

- **Chế độ:** `fast` (concurrency `[1]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** A10
- **3 node (tác vụ):** W2
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU A10

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W2 | 1 | vanilla | 16.39 | 57.4 | 1.000 | — | — | 19641.9 |
| W2 | 1 | static | 11.14 | 81.5 | 1.472 | 0.256 | 1.768 | 19677.9 |
| W2 | 1 | adaptive | 11.43 | 81.0 | 1.434 | 0.284 | 1.740 | 19677.9 |
