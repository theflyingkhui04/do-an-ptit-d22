# Replay hiệu chỉnh chi phí bước trực tuyến — A10 (flexsds-fast-a10-0112)

| Workload | Bước | Giữ nguyên K | K0 sau (bước, B≥25) | Đổi K ở B≥25 (ghi / replay) | K ở B≥25 (ghi) | K ở B≥25 (replay) |
|---|---|---|---|---|---|---|
| W1_V3 | 127054 | 95.6% | 16 | 0 / 1 | {'1': 1.0} | {'0': 0.9953, '1': 0.0047} |
| W2 | 9511 | 98.9% | — | 0 / 0 | {'1': 1.0} | {'1': 1.0} |
| W3 | 54950 | 100.0% | — | 0 / 0 | {'1': 1.0} | {'1': 1.0} |

| Tiêu chí (đề xuất, chờ Dương xác nhận) | Kết quả |
|---|---|
| W1 K1->K0 within 20 steps at B>=25 | PASS |
| W2 and W3 keep K on >=95% of decisions | PASS |
| no extra switching at B>=25 | PASS |
