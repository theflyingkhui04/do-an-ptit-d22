"use client";

import { ChevronRight, Gauge, Play } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";

import { LineChart, type Series } from "@/components/charts";
import type { PageId } from "@/components/Console";
import {
  Button,
  Dot,
  EndpointChips,
  NeedEndpoint,
  Notice,
  PageHead,
  Pill,
  ReferencePicker,
  Spinner,
  baseModel,
  cx,
  defaultTarget,
  endpointColors,
  runColors,
  secondsSince,
  useNow,
} from "@/components/ui";
import type { Api, BenchCell, BenchConfig, BenchRun, Endpoint, SpeedResult } from "@/lib/api";
import { formatMs, formatNumber, formatSpeedup } from "@/lib/format";
import { useI18n, type Dict, type Lang } from "@/lib/i18n";
import { M3_05_SPEEDUP, OFFICIAL_LOADS } from "@/lib/official";

type Workload = "W1" | "W2" | "W3";
type PresetKey = "quick" | "full";
type MetricKey = "tpot" | "ttft" | "latency" | "throughput";

// The concurrency levels of `flexsds benchmark --mode fast|full`, with fewer requests so that a run takes minutes
// (the API sends at least as many requests as simultaneous users).
const LEVELS: Record<PresetKey, number[]> = { quick: [1, 8, 32], full: [1, 2, 4, 8, 16, 32] };
const REQUESTS = { requests: 8, repeats: 1, warmup: 3 };
const FINAL = ["done", "failed", "interrupted"];
// runs of the former single-invoice mode may still be saved
const speedRuns = (runs: BenchRun[]) => runs.filter((r) => r.kind === "speed");
const OFFICIAL_COLORS = ["var(--lane-1)", "var(--lane-2)", "var(--lane-3)"];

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

function Segmented<T extends string>({ label, value, options, onChange }: {
  label: string;
  value: T;
  options: [T, ReactNode][];
  onChange: (value: T) => void;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex max-w-full flex-wrap rounded-full border border-line bg-sunken p-0.5">
      {options.map(([key, text]) => (
        <button
          key={key}
          type="button"
          role="radio"
          aria-checked={value === key}
          onClick={() => onChange(key)}
          className={cx("rounded-full px-3 py-0.5 text-[13px]", value === key ? "bg-surface font-semibold text-ink shadow-sm" : "text-ink-2")}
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
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line">
        <div role="tablist" aria-label={t.metricTabsAria} className="grid w-full grid-cols-2 gap-1 sm:flex sm:w-auto sm:flex-wrap">
          {(Object.keys(METRIC_META) as MetricKey[]).map((k) => (
            <button
              key={k}
              type="button"
              role="tab"
              aria-selected={k === metric}
              onClick={() => setMetric(k)}
              className={cx("-mb-px border-b-2 px-3 py-2 text-[13.5px]", k === metric ? "border-ink font-semibold text-ink" : "border-transparent text-ink-2 hover:text-ink")}
            >
              {t.metricLabels[k]}
            </button>
          ))}
        </div>
        {referenceId && (
          <div className="pb-1.5">
            <ReferencePicker
              options={rawIds.map((id) => ({ id, name: names[id] }))}
              value={referenceId}
              onChange={setRefChoice}
              colors={colors}
            />
          </div>
        )}
      </div>

      {result.loads.length <= 3 ? (
        <div className="grid gap-3.5 [grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr))]">
          {result.loads.map((load) => {
            const max = Math.max(1, ...ids.map((id) => value(id, load) ?? 0));
            const base = referenceId ? value(referenceId, load) : null;
            return (
              <div key={load} role="group" aria-label={t.concurrencyGroup(load)} className="grid content-start gap-2.5 rounded-xl border border-line px-3.5 py-3">
                <h4 className="text-[13px] font-semibold text-ink-2">{t.concurrencyGroup(load)}</h4>
                {ids.map((id) => {
                  const v = value(id, load);
                  const ratio = v !== null && base ? ratioOf(metric, base, v) : null;
                  return (
                    <div key={id} className="grid grid-cols-[minmax(0,8.5em)_minmax(0,1fr)_auto] items-center gap-2.5 text-[13px]">
                      <span className="flex min-w-0 items-center gap-1.5 font-semibold" title={names[id]}>
                        <Dot color={colors[id] ?? "var(--ink-2)"} />
                        <span className="min-w-0 leading-tight [overflow-wrap:anywhere]">{names[id]}</span>
                      </span>
                      <span className="h-3.5 overflow-hidden rounded bg-sunken">
                        <span className="block h-full rounded" style={{ width: `${v === null ? 0 : Math.max(2, (v / max) * 100)}%`, background: colors[id] ?? "var(--ink-2)" }} />
                      </span>
                      <span className="grid min-w-[7.5em] justify-items-end leading-tight">
                        <b className="num">{v === null ? "—" : fmt(v)}</b>
                        {id !== referenceId && ratio !== null && (
                          <small className={cx("whitespace-nowrap text-[11.5px] font-semibold", ratio >= 1 ? "text-good" : "text-bad")}>{compared(metric, ratio, lang, t)}</small>
                        )}
                      </span>
                    </div>
                  );
                })}
              </div>
            );
          })}
        </div>
      ) : (
        <div className="overflow-x-auto rounded-xl border border-line px-3.5 py-3">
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

      <details className="group rounded-lg border border-line">
        <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-2 text-[13px] font-semibold text-ink-2 [&::-webkit-details-marker]:hidden">
          <ChevronRight aria-hidden className="size-3.5 transition-transform group-open:rotate-90" />{t.fullTableToggle}
        </summary>
        <div className="overflow-x-auto border-t border-line">
          <table className="w-full min-w-[720px] text-left text-[13.5px]" aria-label={t.fullTableAria}>
            <thead className="bg-sunken text-ink-3">
              <tr>
                {[t.colEndpoint, t.colConcurrency, "TTFT p50", "TPOT p50", t.colLatencyP50, t.colThroughput, t.colSuccess].map((h, i) => (
                  <th key={h} className={cx("px-3 py-2 font-semibold", i > 0 && "text-right")}>{h}</th>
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
  const { lang, t } = useI18n();
  const data = M3_05_SPEEDUP[workload];
  const series: Series[] = Object.entries(data).map(([name, values], i) => ({ name, color: OFFICIAL_COLORS[i], values }));
  return (
    <div className="grid gap-4">
      <div className="overflow-x-auto rounded-xl border border-line px-3.5 py-3">
        <LineChart
          label={t.officialSpeedupTitle}
          loads={OFFICIAL_LOADS}
          series={series}
          format={(v) => formatSpeedup(v, lang)}
          reference={1}
          referenceLabel={t.officialSpeedupRef}
        />
      </div>
      <div className="overflow-x-auto rounded-xl border border-line">
        <table className="w-full min-w-[560px] text-[13.5px]" aria-label={t.officialSpeedupTitle}>
          <thead className="bg-sunken text-[12px] text-ink-3">
            <tr>
              <th className="px-3.5 py-2 text-left font-medium">{t.colDecodingMethod}</th>
              {OFFICIAL_LOADS.map((l) => <th key={l} className="px-3.5 py-2 text-right font-medium">C={l}</th>)}
            </tr>
          </thead>
          <tbody className="num">
            <tr className="border-t border-line">
              <td className="px-3.5 py-2"><span className="inline-flex items-center gap-2 font-bold"><Dot color="var(--lane-ref)" />vanilla</span></td>
              {OFFICIAL_LOADS.map((l) => <td key={l} className="px-3.5 py-2 text-right font-semibold text-ink-3">1×</td>)}
            </tr>
            {series.map((s) => (
              <tr key={s.name} className="border-t border-line">
                <td className="px-3.5 py-2"><span className="inline-flex items-center gap-2 font-bold"><Dot color={s.color} />{s.name}</span></td>
                {s.values.map((v, i) => (
                  <td key={i} className={cx("px-3.5 py-2 text-right text-[15px] font-bold", v !== null && (v >= 1 ? "text-good" : "text-bad"))}>{v === null ? "—" : formatSpeedup(v, lang)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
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
  const { t } = useI18n();
  const [selected, setSelected] = useState<string[]>(() => defaultTarget(endpoints, 6));
  const [workload, setWorkload] = useState<Workload>("W1");
  const [preset, setPreset] = useState<PresetKey>("quick");
  const [runs, setRuns] = useState<BenchRun[]>([]);
  const [current, setCurrent] = useState<BenchRun | null>(null);
  const [shownId, setShownId] = useState<string | null>(null);
  const [official, setOfficial] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const alive = useRef(true);
  const colors = endpointColors(endpoints);
  const running = current !== null && !FINAL.includes(current.status);
  useEffect(() => onBusy?.(running), [running, onBusy]); // the sidebar marks pages with running work
  const now = useNow(running);

  const poll = useCallback(
    async (runId: string) => {
      for (;;) {
        const run = await api.bench(runId);
        if (!alive.current) return;
        setCurrent(run);
        if (FINAL.includes(run.status)) {
          setShownId(run.run_id);
          setOfficial(false);
          const { runs: list } = await api.benches();
          if (alive.current) setRuns(speedRuns(list));
          return;
        }
        await new Promise((resolve) => setTimeout(resolve, pollMs));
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
        <p className="flex items-center gap-2 text-[14px] text-ink-2">
          <Spinner />
          {t.workloadNames[(c.workload ?? "W1") as Workload]}
        </p>
        <div role="progressbar" aria-label={t.progressAria} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct} className="h-2.5 overflow-hidden rounded-full bg-sunken">
          <div className="h-full rounded-full bg-ink transition-[width]" style={{ width: `${Math.max(pct, 3)}%` }} />
        </div>
        <p className="num flex flex-wrap gap-x-4 text-[13.5px] text-ink-2">
          <span>{total ? <><b className="text-ink">{done}/{total}</b> {t.requestsUnit}</> : t.preparing}</span>
          <span>{t.elapsedLabel}: <b className="text-ink">{secondsSince(Date.parse(current.created_at), now)} s</b></span>
        </p>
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
      <div className="grid justify-items-center gap-2 rounded-xl border border-dashed border-line px-4 py-9 text-ink-3">
        <Gauge aria-hidden className="size-7" strokeWidth={1.6} />
        <b className="text-ink-2">{t.notMeasured}</b>
      </div>
    );
  }

  const speedViews: [string, string][] = [
    ["live", shown && shown.run_id !== current?.run_id ? t.pastRunTab(when(shown.created_at)) : t.liveRunTab],
    ["official", t.officialM305],
  ];

  return (
    <>
      <PageHead title={t.pageResult} />

      <section aria-label={t.configAria} className="grid gap-2.5 rounded-xl border border-line bg-surface p-[18px]">
        <form
          onSubmit={(event) => {
            event.preventDefault();
            void start();
          }}
          className="grid gap-3 rounded-xl border border-line bg-surface px-4 py-3"
        >
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
            <span className="flex flex-wrap items-center gap-2">
              <span className="text-[13px] text-ink-3">{t.workloadLabel}</span>
              <Segmented label={t.workloadLabel} value={workload} onChange={setWorkload} options={(Object.keys(t.workloadNames) as Workload[]).map((w) => [w, t.workloadNames[w]])} />
            </span>
            <span className="flex flex-wrap items-center gap-2">
              <span className="text-[13px] text-ink-3">{t.presetLabel}</span>
              <Segmented label={t.presetAria} value={preset} onChange={setPreset} options={[["quick", t.presetQuick], ["full", t.presetFull]]} />
            </span>
            <span className="flex flex-wrap items-center gap-2">
              <span className="text-[13px] text-ink-3">{t.colConcurrency}</span>
              <span aria-label={t.levelsAria} className="inline-flex flex-wrap gap-1">
                {LEVELS[preset].map((level) => <b key={level} className="num min-w-7 rounded-md border border-line bg-sunken px-1.5 text-center text-[12.5px] font-semibold">{level}</b>)}
              </span>
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-2">
            <span className="text-[13px] text-ink-3">{t.selectLlm}</span>
            <EndpointChips
              endpoints={endpoints}
              selected={selected}
              onToggle={(id) => setSelected((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id].slice(-6)))}
            />
            <Button type="submit" icon={Play} loading={running} disabled={running || ids.length === 0} className="ml-auto">
              {running ? t.measuringBtn : t.startBench}
            </Button>
          </div>
        </form>
        {models.size > 1 && <Notice tone="warn">{t.diffModelsWarn(models.size)}</Notice>}
        {error && <Notice tone="bad">{error}</Notice>}
      </section>

      <section aria-label={t.resultsHeading} className="grid gap-4 rounded-xl border border-line bg-surface p-[18px]">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
          <h2 className="text-[15px] font-bold">{running ? t.runningHeading : t.resultsHeading}</h2>
          {!running && (
            <span className="ml-auto">
              <Segmented label={t.viewAria} value={official ? "official" : "live"} onChange={(v) => setOfficial(v === "official")} options={speedViews} />
            </span>
          )}
        </div>
        {body}
      </section>

      <section aria-label={t.historyTitle} className="overflow-hidden rounded-xl border border-line bg-surface">
        <h2 className="border-b border-line px-[18px] py-3.5 text-[15px] font-bold">{t.historyTitle}</h2>
        {runs.length === 0 ? (
          <p className="px-[18px] py-3.5 text-[13px] text-ink-3">{t.historyEmpty}</p>
        ) : (
          <ul className="divide-y divide-line">
            {runs.map((r) => (
              <li key={r.run_id}>
                <button
                  type="button"
                  onClick={() => { setShownId(r.run_id); setOfficial(false); }}
                  aria-current={!official && shown?.run_id === r.run_id}
                  className={cx("grid w-full grid-cols-[auto_minmax(0,1fr)] items-center gap-x-3 gap-y-0.5 px-[18px] py-2.5 text-left hover:bg-sunken sm:grid-cols-[auto_minmax(0,1fr)_auto]", !official && shown?.run_id === r.run_id && "bg-sunken")}
                >
                  <Pill tone={r.status === "done" ? "good" : r.status === "failed" ? "bad" : r.status === "interrupted" ? "warn" : "idle"}>
                    {t.runStatusLabels[r.status] ?? r.status}
                  </Pill>
                  <span className="min-w-0">
                    <b className="block font-semibold">
                      {t.workloadNames[(r.config.workload ?? "W1") as Workload]} · C={(r.config.loads ?? []).join(", ")}
                    </b>
                    <small className="text-[12.5px] text-ink-3">
                      {r.config.endpoint_ids.length} {t.endpointsUnit}{r.progress.total ? ` · ${r.progress.total} ${t.requestsUnit}` : ""}
                    </small>
                  </span>
                  <span className="col-start-2 text-[12.5px] text-ink-3 sm:col-start-auto">{when(r.created_at)}</span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </>
  );
}
