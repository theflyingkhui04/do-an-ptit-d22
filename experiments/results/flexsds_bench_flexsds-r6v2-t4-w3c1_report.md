# Báo cáo benchmark đa GPU — flexsds-r6v2-t4-w3c1

- **Chế độ:** `fast` (concurrency `[1]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** T4
- **3 node (tác vụ):** W3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU T4

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W3 | 1 | vanilla | 26.49 | 37.2 | 1.000 | — | — | 13018.2 |
| W3 | 1 | static | 19.18 | 50.8 | 1.382 | 0.257 | 1.772 | 13052.2 |
| W3 | 1 | adaptive | 20.11 | 48.3 | 1.318 | 0.261 | 1.747 | 13052.2 |
