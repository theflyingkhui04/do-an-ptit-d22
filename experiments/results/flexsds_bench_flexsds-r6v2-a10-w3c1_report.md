# Báo cáo benchmark đa GPU — flexsds-r6v2-a10-w3c1

- **Chế độ:** `fast` (concurrency `[1]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** A10
- **3 node (tác vụ):** W3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU A10

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W3 | 1 | vanilla | 16.42 | 60.7 | 1.000 | — | — | 19642.5 |
| W3 | 1 | static | 10.89 | 90.5 | 1.507 | 0.258 | 1.774 | 19678.5 |
| W3 | 1 | adaptive | 11.08 | 89.6 | 1.482 | 0.273 | 1.752 | 19680.5 |
