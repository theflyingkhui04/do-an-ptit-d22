# Báo cáo benchmark đa GPU — flexsds-r6v2-t4-w2c1

- **Chế độ:** `fast` (concurrency `[1]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** T4
- **3 node (tác vụ):** W2
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU T4

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W2 | 1 | vanilla | 27.01 | 32.8 | 1.000 | — | — | 13016.6 |
| W2 | 1 | static | 18.91 | 44.8 | 1.428 | 0.269 | 1.806 | 13050.6 |
| W2 | 1 | adaptive | 20.19 | 42.8 | 1.337 | 0.278 | 1.762 | 13050.6 |
