# Báo cáo benchmark đa GPU — flexsds-fast-t4-0112-w23

- **Chế độ:** `fast` (concurrency `[1, 8, 32]`, 3 warm-up + 5 × 32 request/ô)
- **Phần cứng Modal:** T4
- **3 node (tác vụ):** W2, W3
- **3 làn:** vanilla, static, adaptive
- **Mô hình:** target `Qwen/Qwen2.5-7B-Instruct-AWQ`, draft `duckhoi/qwen2.5-7b-eagle3.1-speculator` (`eagle3`, static `K=3`, adaptive `max_k=4`)
- **Quy tắc tăng tốc:** `speedup_vs_vanilla` luôn tính trên **cùng GPU, cùng workload, cùng concurrency**.

## GPU T4

| Workload | Concurrency | Làn | TPOT p50 (ms) | Throughput (tok/s) | Speedup vs vanilla | α | τ | VRAM peak (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| W2 | 1 | vanilla | 26.36 | 34.1 | 1.000 | — | — | 13016.9 |
| W2 | 1 | static | 18.31 | 46.6 | 1.440 | 0.269 | 1.806 | 13050.9 |
| W2 | 1 | adaptive | 20.76 | 42.8 | 1.270 | 0.278 | 1.762 | 13050.9 |
| W2 | 8 | vanilla | 39.72 | 153.6 | 1.000 | — | — | 13292.9 |
| W2 | 8 | static | 44.51 | 144.4 | 0.892 | 0.268 | 1.805 | 13400.9 |
| W2 | 8 | adaptive | 42.37 | 152.7 | 0.937 | 0.406 | 1.566 | 13402.9 |
| W2 | 32 | vanilla | 81.42 | 220.2 | 1.000 | — | — | 13292.9 |
| W2 | 32 | static | 106.22 | 185.5 | 0.766 | 0.266 | 1.799 | 13482.9 |
| W2 | 32 | adaptive | 87.18 | 207.5 | 0.934 | 0.322 | 1.397 | 13404.9 |
| W3 | 1 | vanilla | 25.87 | 38.4 | 1.000 | — | — | 13016.9 |
| W3 | 1 | static | 18.50 | 52.8 | 1.399 | 0.257 | 1.772 | 13050.9 |
| W3 | 1 | adaptive | 20.39 | 48.2 | 1.269 | 0.261 | 1.747 | 13050.9 |
| W3 | 8 | vanilla | 28.23 | 262.1 | 1.000 | — | — | 13248.9 |
| W3 | 8 | static | 30.04 | 241.2 | 0.940 | 0.261 | 1.782 | 13372.9 |
| W3 | 8 | adaptive | 27.68 | 262.6 | 1.020 | 0.426 | 1.500 | 13254.9 |
| W3 | 32 | vanilla | 48.37 | 502.1 | 1.000 | — | — | 13514.9 |
| W3 | 32 | static | 68.99 | 362.9 | 0.701 | 0.263 | 1.789 | 13528.9 |
| W3 | 32 | adaptive | 51.52 | 471.9 | 0.939 | 0.451 | 1.536 | 13404.9 |
