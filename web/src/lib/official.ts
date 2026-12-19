// Official campaign numbers shown next to live measurements, so the two are never confused.
// Source: experiments/results/flexsds_bench_flexsds-r6v2-*_summary.json (3 warm-up + 5 x 32 requests per cell, every
// group VALID; the A100 is an A100-SXM4-80GB). official.test.ts compares every number with these files.
import type { SpeedResult } from "@/lib/api";

export const OFFICIAL_GPUS = ["T4", "A10", "A100"] as const;
export type OfficialGpu = (typeof OFFICIAL_GPUS)[number];
export const OFFICIAL_LANES = ["vanilla", "static", "adaptive"] as const;
export const OFFICIAL_LOADS = [1, 8, 32];
const REQUESTS_PER_CELL = 160;

type Workload = "W1" | "W2" | "W3";
type Cell = [ttftMs: number, tpotMs: number, latencyMs: number, tokensPerS: number]; // p50, p50, p50, mean

// one Cell per load of OFFICIAL_LOADS
const CELLS: Record<OfficialGpu, Record<Workload, Record<(typeof OFFICIAL_LANES)[number], Cell[]>>> = {
  T4: {
    W1: {
      vanilla: [[2329.705, 29.496, 43924.12, 32.04], [2620.239, 61.499, 82986.406, 118.51], [38872.496, 149.387, 247243.666, 153.45]],
      static: [[2469.216, 23.428, 33520.066, 39.22], [2934.457, 65.315, 86847.906, 113.42], [40723.192, 164.272, 266674.477, 143.43]],
      adaptive: [[2463.392, 23.901, 35620.156, 38.39], [2811.721, 66.316, 89635.263, 109.38], [42895.76, 126.108, 216577.509, 170.07]],
    },
    W2: {
      vanilla: [[270.23, 27.009, 2741.269, 32.8], [654.88, 40.931, 4366.723, 150.9], [4339.296, 83.73, 12147.88, 213.64]],
      static: [[296.64, 18.915, 1926.587, 44.82], [412.264, 44.919, 4538.077, 142.51], [4538.128, 109.406, 14258.239, 180.12]],
      adaptive: [[285.622, 20.194, 2030.118, 42.78], [618.807, 41.936, 4336.104, 151.0], [4534.795, 89.229, 12733.578, 203.48]],
    },
    W3: {
      vanilla: [[139.011, 26.492, 13432.533, 37.25], [191.31, 28.817, 14921.46, 253.69], [2644.885, 49.444, 27225.967, 488.97]],
      static: [[181.434, 19.176, 9807.826, 50.77], [283.162, 30.683, 15853.799, 235.24], [2775.883, 70.883, 39192.05, 351.33]],
      adaptive: [[168.871, 20.105, 10364.629, 48.34], [235.156, 28.16, 14478.212, 257.31], [2777.701, 46.376, 25568.877, 498.06]],
    },
  },
  A10: {
    W1: {
      vanilla: [[468.212, 16.299, 22265.289, 60.01], [529.189, 19.233, 26113.092, 362.74], [7942.888, 26.92, 44615.654, 743.56]],
      static: [[495.606, 9.332, 12819.431, 102.47], [615.74, 17.128, 23334.012, 425.66], [8338.841, 47.413, 73210.679, 517.65]],
      adaptive: [[494.87, 9.71, 13542.85, 98.94], [623.606, 18.099, 24471.359, 406.79], [8316.53, 31.033, 52136.591, 696.84]],
    },
    W2: {
      vanilla: [[97.566, 16.393, 1631.803, 57.4], [239.362, 20.006, 2079.697, 318.89], [1439.33, 28.479, 4100.422, 629.21]],
      static: [[108.956, 11.139, 1058.301, 81.49], [184.175, 17.069, 1685.567, 374.13], [1499.566, 38.2, 4903.871, 509.63]],
      adaptive: [[105.421, 11.431, 1118.401, 81.03], [181.786, 17.422, 1647.465, 375.2], [1511.119, 32.349, 4468.383, 566.3]],
    },
    W3: {
      vanilla: [[50.047, 16.416, 8022.677, 60.73], [67.514, 17.807, 8848.383, 413.79], [980.041, 17.298, 9656.46, 1153.37]],
      static: [[56.392, 10.895, 5524.477, 90.52], [105.163, 11.778, 5961.419, 606.84], [1029.844, 26.696, 14542.305, 908.21]],
      adaptive: [[52.134, 11.076, 5513.91, 89.56], [103.615, 11.825, 5892.6, 594.61], [1029.865, 20.126, 10956.052, 1112.78]],
    },
  },
  A100: {
    W1: {
      vanilla: [[158.991, 11.822, 17638.982, 83.14], [210.97, 24.485, 33249.711, 291.8], [2684.546, 27.954, 42397.617, 720.12]],
      static: [[169.988, 7.421, 10680.892, 132.15], [236.892, 14.849, 19818.878, 475.75], [2783.162, 19.13, 29956.893, 1079.17]],
      adaptive: [[168.101, 7.604, 10457.84, 129.3], [258.724, 15.084, 20997.666, 467.52], [2784.721, 20.115, 31119.212, 1058.41]],
    },
    W2: {
      vanilla: [[47.602, 19.547, 1860.202, 50.13], [96.34, 20.5, 1973.626, 334.2], [539.086, 24.427, 2820.662, 909.05]],
      static: [[51.131, 12.87, 1140.916, 74.61], [77.208, 13.762, 1330.109, 482.97], [557.691, 18.959, 2230.9, 1059.18]],
      adaptive: [[52.225, 13.873, 1213.92, 70.03], [78.69, 14.485, 1391.412, 449.23], [551.655, 19.178, 2237.891, 1048.08]],
    },
    W3: {
      vanilla: [[51.793, 23.653, 11342.387, 42.53], [60.133, 19.819, 9905.072, 366.96], [396.159, 20.463, 10376.18, 1049.11]],
      static: [[59.183, 15.173, 7625.062, 64.26], [74.773, 13.224, 6659.846, 521.14], [401.748, 14.414, 7448.682, 1464.84]],
      adaptive: [[57.026, 15.218, 7642.956, 64.18], [76.071, 13.47, 6806.175, 515.44], [406.061, 14.851, 7608.563, 1407.12]],
    },
  },
};

// The campaign numbers of one GPU and task, as a measurement of three "endpoints".
export function officialRun(gpu: OfficialGpu, workload: Workload): SpeedResult {
  const lanes = CELLS[gpu][workload];
  return {
    kind: "speed", live: false, workload, loads: OFFICIAL_LOADS, requests: 32, repeats: 5, baseline: "vanilla",
    cells: OFFICIAL_LOADS.flatMap((load, i) => OFFICIAL_LANES.map((lane) => {
      const [ttft, tpot, latency, throughput] = lanes[lane][i];
      return {
        endpoint_id: lane, name: lane, load, n: REQUESTS_PER_CELL, n_ok: REQUESTS_PER_CELL, errors: [],
        ttft_ms_p50: ttft, tpot_ms_p50: tpot, latency_ms_p50: latency, throughput_tps: throughput,
        speedup_vs_baseline: lanes.vanilla[i][1] / tpot,
      };
    })),
  };
}

export const WORKLOAD_LABELS: Record<string, string> = {
  W1: "Node 1, trích xuất hoá đơn (W1)",
  W2: "Node 2, sinh SQL (W2)",
  W3: "Node 3, viết báo cáo (W3)",
};

// Invoices tried on vanilla, static K = 3 and adaptive on 19/12, all three reading every amount right.
// Left out: m0_04_001 shows a customer's card number and name, and on m0_04_015 the model reads the cash the
// customer handed over as the invoice total.
export const SAMPLES = [
  { id: "m0_04_021", file: "/samples/m0_04_021.jpg", label: "Nhà sách Cẩm Phả, 14/08/2020" },
  { id: "m0_04_029", file: "/samples/m0_04_029.jpg", label: "MINIMART ANAN, 16/08/2020, 69.000đ" },
  { id: "m0_04_018", file: "/samples/m0_04_018.jpg", label: "Thức Coffee, 21/04/2019" },
];
