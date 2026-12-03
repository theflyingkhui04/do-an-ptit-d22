import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { OFFICIAL_GPUS, OFFICIAL_LANES, OFFICIAL_LOADS, officialRun, type OfficialGpu } from "@/lib/official";

interface Cell {
  gpu: string; workload: string; concurrency: number; lane: string; _total_requests: number;
  ttft_p50: number; tpot_p50: number; e2e_p50: number; throughput: number; speedup_vs_vanilla: number;
}

// the final campaign: one summary per group of rows, every one of them VALID
const DIR = join(process.cwd(), "..", "experiments", "results");
const GPU: Record<string, OfficialGpu> = { "Tesla T4": "T4", "NVIDIA A10": "A10", "NVIDIA A100-SXM4-80GB": "A100" };
const summaries = readdirSync(DIR)
  .filter((name) => /^flexsds_bench_flexsds-r6v2-.*_summary\.json$/.test(name))
  .map((name) => JSON.parse(readFileSync(join(DIR, name), "utf8")) as { scientific_status: string; cells: Cell[] });

describe("official numbers", () => {
  it("are the 81 cells of the final campaign, to the last digit shown", () => {
    const cells = summaries.flatMap((s) => s.cells);
    expect(cells).toHaveLength(81);
    for (const s of summaries) expect(s.scientific_status).toBe("VALID");
    for (const c of cells) {
      const run = officialRun(GPU[c.gpu], c.workload.slice(0, 2) as "W1" | "W2" | "W3");
      const mine = run.cells.find((x) => x.endpoint_id === c.lane && x.load === c.concurrency)!;
      const where = `${c.gpu} ${c.workload} c${c.concurrency} ${c.lane}`;
      expect([mine.ttft_ms_p50, mine.tpot_ms_p50, mine.latency_ms_p50, mine.throughput_tps], where).toEqual([c.ttft_p50, c.tpot_p50, c.e2e_p50, c.throughput]);
      expect([mine.n, mine.n_ok], where).toEqual([c._total_requests, c._total_requests]);
      const base = run.cells.find((x) => x.endpoint_id === "vanilla" && x.load === c.concurrency)!;
      expect(base.tpot_ms_p50! / mine.tpot_ms_p50!, where).toBeCloseTo(c.speedup_vs_vanilla, 2);
    }
  });

  it("cover three GPUs, three lanes and the three concurrency levels", () => {
    expect([OFFICIAL_GPUS, OFFICIAL_LANES, OFFICIAL_LOADS]).toEqual([["T4", "A10", "A100"], ["vanilla", "static", "adaptive"], [1, 8, 32]]);
    const run = officialRun("A10", "W1");
    expect([run.loads, run.baseline, run.cells.length]).toEqual([[1, 8, 32], "vanilla", 9]);
  });
});
