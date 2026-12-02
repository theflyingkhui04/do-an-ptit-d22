# Báo cáo benchmark đa GPU — flexsds-r6v2-a100-w3c1

- **Chế độ:** `fast` (concurrency `[1]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** A100
- **3 node (tác vụ):** W3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU A100

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W3 | 1 | vanilla | 23.65 | 42.5 | 1.000 | — | — | 70057.1 |
| W3 | 1 | static | 15.17 | 64.3 | 1.559 | 0.259 | 1.777 | 70095.1 |
| W3 | 1 | adaptive | 15.22 | 64.2 | 1.554 | 0.243 | 1.773 | 70097.1 |
