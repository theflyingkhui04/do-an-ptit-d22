# Báo cáo benchmark đa GPU — flexsds-r6v2-a10-w1c1

- **Chế độ:** `fast` (concurrency `[1]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** A10
- **3 node (tác vụ):** W1_V3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU A10

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W1_V3 | 1 | vanilla | 16.30 | 60.0 | 1.000 | — | — | 20008.2 |
| W1_V3 | 1 | static | 9.33 | 102.5 | 1.747 | 0.414 | 2.117 | 20192.2 |
| W1_V3 | 1 | adaptive | 9.71 | 98.9 | 1.679 | 0.369 | 2.196 | 20192.2 |
