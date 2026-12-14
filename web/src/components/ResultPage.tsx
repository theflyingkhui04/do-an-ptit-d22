"use client";

import { ChevronRight, Gauge, Play } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";

import { LineChart } from "@/components/charts";
import type { PageId } from "@/components/Console";
import {
  Button,
  Dot,
  EndpointChips,
  H2,
  NeedEndpoint,
  Notice,
  PANEL,
  PageHead,
  Pill,
  ReferencePicker,
  SEG,
  Spinner,
  baseModel,
  cx,
  defaultTarget,
  endpointColors,
  runColors,
  secondsSince,
  segItem,
  useNow,
} from "@/components/ui";
import { isRefusal, type Api, type BenchCell, type BenchConfig, type BenchRun, type Endpoint, type SpeedResult } from "@/lib/api";
import { formatMs, formatNumber, formatSpeedup } from "@/lib/format";
import { useI18n, type Dict, type Lang } from "@/lib/i18n";
import { durationText } from "@/lib/liveness";
import { OFFICIAL_GPUS, officialRun, type OfficialGpu } from "@/lib/official";

type Workload = "W1" | "W2" | "W3";
type PresetKey = "quick" | "full";
type MetricKey = "tpot" | "ttft" | "latency" | "throughput";

// The concurrency levels of `flexsds benchmark --mode fast|full`, with fewer requests so that a run takes minutes
// (the API sends at least as many requests as simultaneous users).
const LEVELS: Record<PresetKey, number[]> = { quick: [1, 8, 32], full: [1, 2, 4, 8, 16, 32] };
const REQUESTS = { requests: 8, repeats: 1, warmup: 3 };
const FINAL = ["done", "failed", "interrupted"];
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
// runs of the former single-invoice mode may still be saved
const speedRuns = (runs: BenchRun[]) => runs.filter((r) => r.kind === "speed");
// as a live run of a vanilla and an adaptive endpoint
const OFFICIAL_COLORS = { vanilla: "var(--lane-1)", adaptive: "var(--lane-2)", static: "var(--lane-3)" };

const METRIC_META: Record<MetricKey, { lower: boolean; read: (c: BenchCell) => number | null; format: (v: number, lang: Lang) => string }> = {
  tpot: { lower: true, read: (c) => c.tpot_ms_p50, format: (v, lang) => `${formatNumber(Math.round(v * 10) / 10, lang)} ms` },
  ttft: { lower: true, read: (c) => c.ttft_ms_p50, format: (v, lang) => formatMs(v, lang) },
  latency: { lower: true, read: (c) => c.latency_ms_p50, format: (v, lang) => formatMs(v, lang) },
  throughput: { lower: false, read: (c) => c.throughput_tps, format: (v, lang) => `${formatNumber(Math.round(v), lang)} tok/s` },
};

function when(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const two = (n: number) => String(n).padStart(2, "0");
  return `${two(d.getDate())}/${two(d.getMonth() + 1)} ${two(d.getHours())}:${two(d.getMinutes())}`;
}

function compared(metric: MetricKey, ratio: number, lang: Lang, t: Dict): string {
  if (Math.abs(ratio - 1) < 0.005) return t.equalShort;
  const sp = formatSpeedup(ratio > 1 ? ratio : 1 / ratio, lang);
  if (METRIC_META[metric].lower) return ratio > 1 ? t.fasterShort(sp) : t.slowerShort(sp);
  return ratio > 1 ? t.higherShort(sp) : t.lowerShort(sp);
}

const ratioOf = (metric: MetricKey, base: number, mine: number) => (METRIC_META[metric].lower ? base / mine : mine / base);

function Segmented<T extends string>({ label, value, options, onChange, fill }: {
  label: string;
  value: T;
  options: [T, ReactNode][];
  onChange: (value: T) => void;
  fill?: boolean; // takes the whole line on a phone
}) {
  return (
    <div role="radiogroup" aria-label={label} className={cx(SEG, fill && "max-sm:flex max-sm:w-full max-sm:[&>button]:grow")}>
      {options.map(([key, text]) => (
        <button
          key={key}
          type="button"
          role="radio"
          aria-checked={value === key}
          onClick={() => onChange(key)}
          className={segItem(value === key)}
        >
          {text}
        </button>
      ))}
    </div>
  );
}

function SpeedLive({ result, colors: known }: { result: SpeedResult; colors: Record<string, string> }) {
  const { lang, t } = useI18n();
  const [metric, setMetric] = useState<MetricKey>("tpot");
  const rawIds = [...new Set(result.cells.map((c) => c.endpoint_id))];
  const colors = runColors(rawIds, known);
  const names = Object.fromEntries(result.cells.map((c) => [c.endpoint_id, c.name]));
  const [refChoice, setRefChoice] = useState<string | null>(null);
  const referenceId = rawIds.length >= 2
    ? (refChoice && rawIds.includes(refChoice) ? refChoice : (result.baseline && rawIds.includes(result.baseline) ? result.baseline : rawIds[0]))
    : null;
  const ids = [...rawIds].sort((a, b) => Number(b === referenceId) - Number(a === referenceId));
  const m = METRIC_META[metric];
  const cell = (id: string, load: number) => result.cells.find((c) => c.endpoint_id === id && c.load === load);
  const value = (id: string, load: number) => {
    const c = cell(id, load);
    return c ? m.read(c) : null;
  };
  const fmt = (v: number) => m.format(v, lang);

  return (
    <div className="grid gap-5">
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2.5">
        <div role="tablist" aria-label={t.metricTabsAria} className="grid grid-cols-2 gap-0.5 rounded-[10px] bg-sunken p-[3px] max-sm:w-full sm:flex sm:flex-wrap">
          {(Object.keys(METRIC_META) as MetricKey[]).map((k) => (
            <button
              key={k}
              type="button"
              role="tab"
              aria-selected={k === metric}
              onClick={() => setMetric(k)}
              className={segItem(k === metric)}
            >
              {t.metricLabels[k]}
            </button>
          ))}
        </div>
        {referenceId && (
          <ReferencePicker
            options={rawIds.map((id) => ({ id, name: names[id] }))}
            value={referenceId}
            onChange={setRefChoice}
            colors={colors}
          />
        )}
      </div>

      {result.loads.length <= 3 ? (
        <div className="grid gap-x-9 gap-y-6 [grid-template-columns:repeat(auto-fit,minmax(min(100%,272px),1fr))]">
          {result.loads.map((load) => {
            const max = Math.max(1, ...ids.map((id) => value(id, load) ?? 0));
            const base = referenceId ? value(referenceId, load) : null;
            return (
              <div key={load} role="group" aria-label={t.concurrencyGroup(load)} className="grid content-start gap-3">
                <h4 className="border-b border-line pb-1.5 text-[15px] font-semibold">{t.concurrencyGroup(load)}</h4>
                {ids.map((id) => {
                  const v = value(id, load);
                  const ratio = v !== null && base ? ratioOf(metric, base, v) : null;
                  return (
                    <div key={id} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2.5 gap-y-1 text-[14px]">
                      <span className="flex min-w-0 items-center gap-2 font-medium" title={names[id]}>
                        <Dot color={colors[id] ?? "var(--ink-2)"} />
                        <span className="min-w-0 leading-tight [overflow-wrap:anywhere]">{names[id]}</span>
                      </span>
                      <span className="flex items-baseline justify-end gap-2.5">
                        {/* read as value, then comparison; shown with the values in one column on the right */}
                        <b className="num order-last whitespace-nowrap text-[15px]">{v === null ? "—" : fmt(v)}</b>
                        {id !== referenceId && ratio !== null && (
                          <small className={cx("whitespace-nowrap text-[13px] font-medium", ratio >= 1 ? "text-good" : "text-bad")}>{compared(metric, ratio, lang, t)}</small>
                        )}
                      </span>
                      <span className="col-span-2 h-3 overflow-hidden rounded-[3px] bg-sunken">
                        <span className="block h-full rounded-r-[3px]" style={{ width: `${v === null ? 0 : Math.max(2, (v / max) * 100)}%`, background: colors[id] ?? "var(--ink-2)" }} />
                      </span>
                    </div>
                  );
                })}
              </div>
            );
          })}
        </div>
      ) : (
        <div className="overflow-x-auto">
          <LineChart
            label={t.metricLabels[metric]}
            loads={result.loads}
            format={fmt}
            series={ids.map((id) => ({
              name: names[id],
              color: colors[id] ?? "var(--ink-2)",
              dashed: id === referenceId,
              values: result.loads.map((load) => value(id, load)),
            }))}
          />
        </div>
      )}

      <details className="group border-t border-line pt-2">
        <summary className="flex min-h-[34px] cursor-pointer list-none items-center gap-2 text-[14px] font-medium text-ink-2 hover:text-ink [&::-webkit-details-marker]:hidden">
          <ChevronRight aria-hidden className="size-4 transition-transform group-open:rotate-90" />{t.fullTableToggle}
        </summary>
        <div className="mt-1.5 overflow-x-auto rounded-[10px] border border-line">
          <table className="w-full min-w-[720px] text-left text-[14px]" aria-label={t.fullTableAria}>
            <thead className="bg-sunken text-[13px] text-ink-2">
              <tr>
                {[t.colEndpoint, t.colConcurrency, "TTFT p50", "TPOT p50", t.colLatencyP50, t.colThroughput, t.colSuccess].map((h, i) => (
                  <th key={h} className={cx("whitespace-nowrap px-3 py-2 font-medium", i > 0 && "text-right")}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody className="num">
              {result.cells.map((c) => (
                <tr key={`${c.endpoint_id}-${c.load}`} className="border-t border-line">
                  <td className="px-3 py-1.5"><span className="inline-flex items-center gap-2"><Dot color={colors[c.endpoint_id] ?? "var(--ink-2)"} />{c.name}</span></td>
                  <td className="px-3 py-1.5 text-right">{c.load}</td>
                  <td className="px-3 py-1.5 text-right">{formatMs(c.ttft_ms_p50, lang)}</td>
                  <td className="px-3 py-1.5 text-right">{formatMs(c.tpot_ms_p50, lang)}</td>
                  <td className="px-3 py-1.5 text-right">{formatMs(c.latency_ms_p50, lang)}</td>
                  <td className="px-3 py-1.5 text-right">{c.throughput_tps ? `${formatNumber(Math.round(c.throughput_tps), lang)} tok/s` : "—"}</td>
                  <td className={cx("px-3 py-1.5 text-right", c.n_ok < c.n && "text-bad")}>{c.n_ok}/{c.n}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}

function SpeedOfficial({ workload }: { workload: Workload }) {
  const { t } = useI18n();
  const [gpu, setGpu] = useState<OfficialGpu>("A10");
  return (
    <div className="grid gap-4">
      <span className="flex flex-wrap items-center gap-2.5">
        <span className="text-[14px] font-medium text-ink-2">GPU</span>
        <Segmented label={t.officialGpuAria} value={gpu} onChange={setGpu} options={OFFICIAL_GPUS.map((g) => [g, g])} />
      </span>
      <SpeedLive result={officialRun(gpu, workload)} colors={OFFICIAL_COLORS} />
    </div>
  );
}

export default function ResultPage({ api, endpoints, pollMs, go, onBusy }: {
  api: Api;
  endpoints: Endpoint[];
  pollMs: number;
  go: (page: PageId) => void;
  onBusy?: (busy: boolean) => void;
}) {
  const { lang, t } = useI18n();
  const [selected, setSelected] = useState<string[]>(() => defaultTarget(endpoints, 6));
  const [workload, setWorkload] = useState<Workload>("W1");
  const [preset, setPreset] = useState<PresetKey>("quick");
  const [runs, setRuns] = useState<BenchRun[]>([]);
  const [current, setCurrent] = useState<BenchRun | null>(null);
  const [shownId, setShownId] = useState<string | null>(null);
  const [official, setOfficial] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lostSince, setLostSince] = useState<number | null>(null);
  const alive = useRef(true);
  const colors = endpointColors(endpoints);
  const running = current !== null && !FINAL.includes(current.status);
  useEffect(() => onBusy?.(running), [running, onBusy]); // the sidebar marks pages with running work
  const now = useNow(running);

  const poll = useCallback(
    async (runId: string) => {
      for (;;) {
        let run: BenchRun;
        try {
          run = await api.bench(runId);
        } catch (exc) {
          if (isRefusal(exc)) throw exc;
          if (!alive.current) return;
          setLostSince((since) => since ?? Date.now());
          await sleep(pollMs * 3);
          continue;
        }
        if (!alive.current) return;
        setLostSince(null);
        setCurrent(run);
        if (FINAL.includes(run.status)) {
          setShownId(run.run_id);
          setOfficial(false);
          const { runs: list } = await api.benches();
          if (alive.current) setRuns(speedRuns(list));
          return;
        }
        await sleep(pollMs);
      }
    },
    [api, pollMs],
  );

  useEffect(() => {
    alive.current = true;
    api.benches().then(
      ({ runs: list }) => {
        if (!alive.current) return;
        setRuns(speedRuns(list));
        const active = speedRuns(list).find((r) => !FINAL.includes(r.status));
        if (active) poll(active.run_id).catch((exc) => setError((exc as Error).message));
      },
      (exc) => alive.current && setError((exc as Error).message),
    );
    return () => {
      alive.current = false;
    };
  }, [api, poll]);

  if (endpoints.length === 0) return <><PageHead title={t.pageResult} /><NeedEndpoint what={t.pageResult} onGo={() => go("endpoints")} /></>;

  const byId = new Map(endpoints.map((e) => [e.endpoint_id, e]));
  const ids = selected.filter((id) => byId.get(id)?.status !== "down").slice(0, 6);
  const models = new Set(endpoints.filter((e) => ids.includes(e.endpoint_id)).map(baseModel));

  async function start() {
    setError(null);
    const config: BenchConfig = { kind: "speed", endpoint_ids: ids, workload, loads: LEVELS[preset], ...REQUESTS };
    try {
      const { run_id } = await api.startBench(config);
      setCurrent({ run_id, kind: config.kind, status: "queued", config, progress: {}, result: {}, error: null, created_at: new Date().toISOString() });
      await poll(run_id);
    } catch (exc) {
      setError((exc as Error).message);
    }
  }

  // a run is shown once it was measured here or picked from the history, never by itself
  const shown = shownId === null ? null : (runs.find((r) => r.run_id === shownId) ?? (current?.run_id === shownId ? current : null));

  let body: ReactNode = null;
  if (running) {
    const c = current.config;
    const done = current.progress.done ?? 0;
    const total = current.progress.total ?? 0;
    const pct = total ? Math.round((100 * done) / total) : 0;
    body = (
      <div className="grid gap-2.5">
        <p className="flex items-center gap-2 text-[15px] font-medium">
          <Spinner className="text-brand" />
          {t.workloadNames[(c.workload ?? "W1") as Workload]}
        </p>
        <div role="progressbar" aria-label={t.progressAria} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct} className="h-3 overflow-hidden rounded-[4px] bg-sunken">
          <div className="h-full rounded-r-[4px] bg-brand-fill transition-[width]" style={{ width: `${Math.max(pct, 3)}%` }} />
        </div>
        <p className="num flex flex-wrap gap-x-5 text-[14px] text-ink-2">
          <span>{total ? <><b className="text-ink">{done}/{total}</b> {t.requestsUnit}</> : t.preparing}</span>
          <span>{t.elapsedLabel}: <b className="text-ink">{secondsSince(Date.parse(current.created_at), now)} s</b></span>
        </p>
        {lostSince !== null && <Notice tone="bad">{t.lostBackendNotice(durationText((now - lostSince) / 1000, lang))}</Notice>}
      </div>
    );
  } else if (official) {
    body = <SpeedOfficial workload={workload} />;
  } else if (shown) {
    if (shown.status === "failed") body = <Notice tone="bad">{shown.error}</Notice>;
    else if (shown.status === "interrupted") body = <Notice tone="warn">{t.benchInterrupted}</Notice>;
    else if (shown.result.kind === "speed") {
      body = <SpeedLive key={shown.run_id} result={shown.result} colors={colors} />;
    }
  } else {
    body = (
      <div className="grid justify-items-center gap-2.5 px-4 py-10">
        <span className="grid size-14 place-items-center rounded-full bg-brand-soft"><Gauge aria-hidden className="size-7 text-brand" strokeWidth={1.8} /></span>
        <b className="text-[16px]">{t.notMeasured}</b>
      </div>
    );
  }

  const speedViews: [string, string][] = [
    ["live", shown && shown.run_id !== current?.run_id ? t.pastRunTab(when(shown.created_at)) : t.liveRunTab],
    ["official", t.officialTab],
  ];

  return (
    <>
      <PageHead title={t.pageResult} />

      <section aria-label={t.configAria} className={cx(PANEL, "grid gap-3.5 p-5 max-sm:p-4")}>
        <form
          onSubmit={(event) => {
            event.preventDefault();
            void start();
          }}
          className="grid gap-4"
        >
          <div className="flex flex-wrap gap-x-9 gap-y-3.5">
            <span className="grid content-start justify-items-start gap-1.5">
              <span className="text-[14px] font-medium text-ink-2">{t.workloadLabel}</span>
              <Segmented label={t.workloadLabel} value={workload} onChange={setWorkload} options={(Object.keys(t.workloadNames) as Workload[]).map((w) => [w, t.workloadNames[w]])} />
            </span>
            <span className="grid content-start justify-items-start gap-1.5">
              <span className="text-[14px] font-medium text-ink-2">{t.presetLabel}</span>
              <Segmented label={t.presetAria} value={preset} onChange={setPreset} options={[["quick", t.presetQuick], ["full", t.presetFull]]} />
            </span>
            <span className="grid content-start justify-items-start gap-1.5">
              <span className="text-[14px] font-medium text-ink-2">{t.colConcurrency}</span>
              <span aria-label={t.levelsAria} className="inline-flex min-h-9 flex-wrap items-center gap-1.5">
                {LEVELS[preset].map((level) => <b key={level} className="num min-w-8 rounded-[7px] bg-sunken px-2 text-center text-[14px] font-semibold leading-7">{level}</b>)}
              </span>
            </span>
          </div>
          <div className="flex flex-wrap items-end gap-x-4 gap-y-3">
            <span className="-mb-1.5 w-full text-[14px] font-medium text-ink-2">{t.selectLlm}</span>
            <EndpointChips
              endpoints={endpoints}
              selected={selected}
              onToggle={(id) => setSelected((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id].slice(-6)))}
            />
            <Button type="submit" icon={Play} loading={running} disabled={running || ids.length === 0} className="ml-auto min-w-[132px] max-sm:w-full">
              {running ? t.measuringBtn : t.startBench}
            </Button>
          </div>
        </form>
        {models.size > 1 && <Notice tone="warn">{t.diffModelsWarn(models.size)}</Notice>}
        {error && <Notice tone="bad">{error}</Notice>}
      </section>

      <section aria-label={t.resultsHeading} className={cx(PANEL, "grid gap-4 p-5 max-sm:p-4")}>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
          <h2 className={H2}>{running ? t.runningHeading : t.resultsHeading}</h2>
          {!running && (
            <span className="ml-auto max-sm:w-full">
              <Segmented fill label={t.viewAria} value={official ? "official" : "live"} onChange={(v) => setOfficial(v === "official")} options={speedViews} />
            </span>
          )}
        </div>
        {body}
      </section>

      <section aria-label={t.historyTitle} className={cx(PANEL, "overflow-hidden")}>
        <h2 className={cx(H2, "px-5 pb-2 pt-4")}>{t.historyTitle}</h2>
        {runs.length === 0 ? (
          <p className="px-5 pb-5 text-ink-3">{t.historyEmpty}</p>
        ) : (
          <ul className="divide-y divide-line border-t border-line">
            {runs.map((r) => (
              <li key={r.run_id}>
                <button
                  type="button"
                  onClick={() => { setShownId(r.run_id); setOfficial(false); }}
                  aria-current={!official && shown?.run_id === r.run_id}
                  className={cx("grid w-full grid-cols-[92px_minmax(0,1fr)] items-center gap-x-3 gap-y-0.5 px-5 py-3 text-left hover:bg-brand-soft sm:grid-cols-[92px_minmax(0,1fr)_auto]", !official && shown?.run_id === r.run_id && "bg-brand-soft")}
                >
                  <span>
                    <Pill tone={r.status === "done" ? "good" : r.status === "failed" ? "bad" : r.status === "interrupted" ? "warn" : "idle"}>
                      {t.runStatusLabels[r.status] ?? r.status}
                    </Pill>
                  </span>
                  <span className="min-w-0">
                    <b className="block font-semibold">
                      {t.workloadNames[(r.config.workload ?? "W1") as Workload]} · C={(r.config.loads ?? []).join(", ")}
                    </b>
                    <small className="text-[13.5px] text-ink-2">
                      {r.config.endpoint_ids.length} {t.endpointsUnit}{r.progress.total ? ` · ${r.progress.total} ${t.requestsUnit}` : ""}
                    </small>
                  </span>
                  <span className="num col-start-2 text-[14px] text-ink-2 sm:col-start-auto">{when(r.created_at)}</span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </>
  );
}
