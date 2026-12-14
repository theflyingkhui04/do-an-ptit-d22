"use client";

import { Database, Play } from "lucide-react";
import { Fragment, useEffect, useRef, useState, type ReactNode } from "react";

import { BarChart } from "@/components/charts";
import type { PageId } from "@/components/Console";
import { Speed, Summary, Verdict } from "@/components/Summary";
import {
  Button,
  Dot,
  Drawer,
  EndpointChips,
  H2,
  NeedEndpoint,
  Notice,
  PANEL,
  PageHead,
  Pill,
  ReferencePicker,
  ResultTable,
  SEG,
  Spinner,
  cx,
  defaultTarget,
  endpointColors,
  secondsSince,
  segItem,
  useNow,
} from "@/components/ui";
import { ApiError, type Api, type ChartSpec, type DataTable, type Endpoint, type ReportData, type ReportResult } from "@/lib/api";
import { formatMoney, formatMs, formatNumber } from "@/lib/format";
import { useI18n, type Dict } from "@/lib/i18n";

const MONEY = /tien|thue|amount|total|trung_binh/i;
const QUANTITY = /so_luong|quantity|qty/i;
const OCR_SUSPECT_QUANTITY = 1000;
const MAX_ENDPOINTS = 6;
const MD_HEADING = /^#{1,6}\s+(.+?):?\s*$/;
const MD_DASH = /^\s*[-*•]\s/;
const MD_NUMBER = /^\s*\d+[.)]\s/;

interface Answer {
  started: number;
  result?: ReportResult;
  error?: string;
}

interface Round {
  request: string;
  order: string[];
  answers: Record<string, Answer>;
}

function runError(exc: unknown, t: Dict): string {
  if (exc instanceof ApiError && exc.status === 429) return t.errRateLimit;
  return (exc as Error).message;
}

const totalMs = (r: ReportResult) => r.timings_ms.data + r.timings_ms.dashboard + r.timings_ms.report;
const drawn = (r: ReportResult) => r.dashboard.charts.filter((c) => c.type !== "kpi" && r.tables.some((t) => t.key === c.table));

function quantityFlag(table: DataTable, label: string) {
  const index = table.columns.findIndex((c) => QUANTITY.test(c));
  if (index < 0) return undefined;
  return (row: unknown[]) => (typeof row[index] === "number" && (row[index] as number) > OCR_SUSPECT_QUANTITY ? label : null);
}

function Chart({ spec, table }: { spec: ChartSpec; table: DataTable }) {
  const { t } = useI18n();
  if (spec.type === "table") return <ResultTable columns={table.columns} rows={table.rows} max={12} flag={quantityFlag(table, t.ocrSuspectQty)} />;
  const value = table.columns.indexOf(spec.value ?? "");
  const texts = table.columns.map((_, i) => i).filter((i) => i !== value && table.rows.some((r) => typeof r[i] === "string"));
  const unique = texts.find((i) => new Set(table.rows.map((r) => r[i])).size === table.rows.length);
  const labelOf = (r: unknown[]) =>
    unique !== undefined ? String(r[unique] ?? "—") : texts.map((i) => String(r[i] ?? "—")).join(", ");
  const rows = table.rows
    .filter((r) => typeof r[value] === "number")
    .map((r) => [labelOf(r), r[value] as number] as [string, number]);
  const sorted = spec.type === "bar" ? [...rows].sort((a, b) => b[1] - a[1]).slice(0, 8) : rows;
  return <BarChart rows={sorted} horizontal={spec.type === "bar"} unit={MONEY.test(spec.value ?? "") ? "VND" : ""} label={spec.title} />;
}

function Totals({ table }: { table: DataTable }) {
  const { lang, t } = useI18n();
  const row = table.rows[0] ?? [];
  return (
    // a 2 x 2 block, or one row of four when there is room: never three tiles and one alone
    <div className="@container">
      <dl aria-label={t.totalsAria} className={cx(PANEL, "m-0 grid grid-cols-2 overflow-hidden @[700px]:grid-cols-4")}>
        {table.columns.map((c, i) => (typeof row[i] === "number" ? (
          <div key={c} className="-ml-px -mt-px grid min-w-0 gap-0.5 border-l border-t border-line px-5 py-4 max-sm:px-3.5 max-sm:py-3">
            <dt className="text-[14px] text-ink-2">{t.kpiLabels[c] ?? c}</dt>
            <dd className="num m-0 text-[19px] font-bold tracking-[-0.01em] @[480px]:text-[25px] @[480px]:leading-tight">
              {MONEY.test(c) ? <Money text={formatMoney(row[i] as number, "VND", lang)} /> : formatNumber(row[i] as number, lang)}
            </dd>
          </div>
        ) : null))}
      </dl>
    </div>
  );
}

// "2.201.808 VND": the number, and a smaller unit that cannot push it onto two lines
function Money({ text }: { text: string }) {
  const unit = /^(.*\S)\s+(\S+)$/.exec(text);
  if (!unit) return <>{text}</>;
  return <>{unit[1]} <small className="text-[0.58em] font-medium text-ink-2">{unit[2]}</small></>;
}

function ReportText({ text, ungrounded }: { text: string; ungrounded: string[] }) {
  const { t } = useI18n();
  const pattern = ungrounded.length ? new RegExp(`(${ungrounded.map((n) => n.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`) : null;
  const marked = (line: string): ReactNode => (pattern
    ? line.split(pattern).map((part, j) => (ungrounded.includes(part)
      ? <mark key={j} title={t.ungroundedTooltip} className="rounded bg-warn-tint px-0.5 font-semibold text-warn">{part}</mark>
      : part))
    : line);
  // **bold** in the model's Markdown (no space just inside the stars, so "2 ** 3 ** 4" stays as it is);
  // the numbers to check are marked inside and outside it
  const rich = (line: string): ReactNode => line.split(/(\*\*\S(?:[^*]*\S)?\*\*)/).map((part, i) => (
    part.startsWith("**") && part.endsWith("**") && part.length > 4
      ? <strong key={i}>{marked(part.slice(2, -2))}</strong>
      : <Fragment key={i}>{marked(part)}</Fragment>
  ));
  const lines = text.split(/\n+/).filter((p) => p.trim());
  return (
    <div className="max-w-[70ch] text-[15.5px] leading-[1.6] [&>:first-child]:mt-0">
      {lines.map((p, i) => {
        // the model writes Markdown headings ("### Phân tích theo cửa hàng:"): show the words as a heading, not the marks
        const heading = MD_HEADING.exec(p);
        if (heading) return <h4 key={i} className="mt-4 text-[15.5px] font-bold">{rich(heading[1])}</h4>;
        // a list line hangs under its own mark and sits close to the line above it
        const above = lines[i - 1] ?? "";
        const inList = MD_DASH.test(p) || (MD_NUMBER.test(p) && (MD_NUMBER.test(above) || MD_HEADING.test(above)));
        return <p key={i} className={cx(inList ? "mt-1" : "mt-3", MD_DASH.test(p) && "pl-3 -indent-3", inList && MD_NUMBER.test(p) && "pl-4 -indent-4")}>{rich(p)}</p>;
      })}
    </div>
  );
}

function Stats({ result }: { result: ReportResult }) {
  const { lang, t } = useI18n();
  const m = result.report.metrics;
  const cells: [string, string][] = [
    [t.statLatency, formatMs(totalMs(result), lang)],
    ["TTFT", formatMs(m?.ttft_ms, lang)],
    ["TPOT", formatMs(m?.tpot_ms, lang)],
    [t.statTokens, formatNumber(m?.completion_tokens, lang)],
  ];
  return (
    <dl className="m-0 flex flex-wrap justify-between gap-x-5 gap-y-1.5 border-y border-line py-2.5">
      {cells.map(([term, value]) => (
        <div key={term} className="grid">
          <dt className="text-[13px] leading-tight text-ink-2">{term}</dt>
          <dd className="num m-0 whitespace-nowrap text-[15.5px] font-semibold">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function Column({ endpoint, color, answer, base, viewing, onView, now }: {
  endpoint: Endpoint;
  color: string;
  answer: Answer;
  base?: ReportResult;
  viewing: boolean;
  onView: () => void;
  now: number;
}) {
  const { t } = useI18n();
  const r = answer.result;
  const pill = answer.error ? <Pill tone="bad">{t.statusError}</Pill>
    : !r ? <Pill tone="idle"><Spinner className="size-3.5" />{t.statusGenerating(secondsSince(answer.started, now))}</Pill>
    : r.report.status === "ok" ? <Pill tone="good">{t.statusGenerated}</Pill> : <Pill tone="bad">{t.statusGenFailed}</Pill>;
  let body: ReactNode;
  if (answer.error) body = <p role="alert" className="text-bad">{answer.error}</p>;
  else if (!r) body = <p className="text-ink-3">{t.node3RunningText}</p>;
  else {
    const ungrounded = r.number_check.ungrounded;
    const foreign = r.language_check?.foreign_words ?? [];
    const baseTables = base && base !== r ? new Set(drawn(base).map((c) => c.table)) : null;
    body = (
      <>
        {r.report.status === "ok" && r.report.text
          ? <ReportText text={r.report.text} ungrounded={ungrounded} />
          : <p role="alert" className="text-bad">{t.node3FailedPrefix} {r.report.error ?? r.report.status}</p>}
        <Stats result={r} />
        <div className="flex flex-wrap gap-1.5">
          {r.report.status === "ok" && (ungrounded.length === 0
            ? <Pill tone="good">{t.numbersVerified(r.number_check.numbers)}</Pill>
            : <Pill tone="warn">{t.numbersUnverified(ungrounded.length, ungrounded.join(", "))}</Pill>)}
          {foreign.length > 0 && <Pill tone="warn">{t.foreignWordsFlag(foreign.join(", "))}</Pill>}
          {r.dashboard.status === "fallback" && (
            <span title={r.dashboard.error ?? undefined} className="inline-flex min-h-6 items-center rounded-[7px] bg-warn-tint px-2 py-0.5 text-[13px] font-medium text-warn">
              {t.fallbackDashboard}
            </span>
          )}
        </div>
        {drawn(r).length > 0 && (
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5 text-[13.5px] text-ink-2">
            <span>{t.selectedCharts}</span>
            {drawn(r).map((c) => {
              const differs = baseTables !== null && !baseTables.has(c.table);
              return (
                <span
                  key={`${c.table}-${c.type}`}
                  data-diff={differs || undefined}
                  className={cx("rounded-[7px] px-2 py-0.5", differs ? "bg-warn-tint text-warn" : "bg-sunken text-ink-2")}
                >
                  {c.title}
                </span>
              );
            })}
            <button type="button" onClick={onView} disabled={viewing} className="min-h-7 font-semibold text-brand enabled:hover:underline disabled:font-medium disabled:text-ink-3">
              {viewing ? t.viewingDashboard : t.viewDashboard}
            </button>
          </div>
        )}
      </>
    );
  }
  return (
    <article aria-label={endpoint.name} className={cx(PANEL, "grid content-start overflow-hidden")}>
      <header className="flex flex-wrap items-center gap-x-2.5 gap-y-1.5 px-5 pb-1 pt-4">
        <span className="flex min-w-0 items-center gap-2.5 text-[16px] font-bold"><Dot color={color} className="size-3" /><span className="truncate">{endpoint.name}</span></span>
        <span className="ml-auto">{pill}</span>
      </header>
      <div className="grid min-w-0 gap-3 px-5 pb-4 pt-1.5">{body}</div>
    </article>
  );
}

function Compare({ base, others, colors }: {
  base: { endpoint: Endpoint; result: ReportResult };
  others: { endpoint: Endpoint; result: ReportResult }[];
  colors: Record<string, string>;
}) {
  const { t } = useI18n();
  const baseCharts = new Set(drawn(base.result).map((c) => c.table));
  const side = (endpoint: Endpoint, r: ReportResult) => ({ name: endpoint.name, color: colors[endpoint.endpoint_id], tpotMs: r.report.metrics?.tpot_ms });
  return (
    <Summary
      refName={base.endpoint.name}
      columns={[t.colCharts, t.colReport, t.colSpeed]}
      rows={others.map(({ endpoint, result: r }) => {
        const mine = new Set(drawn(r).map((c) => c.table));
        const shared = [...mine].filter((table) => baseCharts.has(table)).length;
        const total = Math.max(mine.size, baseCharts.size);
        const checked = r.number_check.numbers - r.number_check.ungrounded.length;
        return {
          id: endpoint.endpoint_id,
          name: endpoint.name,
          color: colors[endpoint.endpoint_id],
          cells: [
            <Verdict key="charts" ok={shared === mine.size && shared === baseCharts.size}>{t.chartsShared(shared, total)}</Verdict>,
            r.report.status === "ok"
              ? <Verdict key="report" ok={checked === r.number_check.numbers}>{t.numbersChecked(checked, r.number_check.numbers)}</Verdict>
              : <Verdict key="report" ok={false}>{t.statusGenFailed}</Verdict>,
            <Speed key="speed" mine={side(endpoint, r)} base={side(base.endpoint, base.result)} />,
          ],
        };
      })}
    />
  );
}

function ScopePicker({ value, onChange }: { value: number | null; onChange: (limit: number | null) => void }) {
  const { t } = useI18n();
  const scopes: [number | null, string, string][] = [
    [5, "5", t.scopeRecent(5)],
    [10, "10", t.scopeRecent(10)],
    [25, "25", t.scopeRecent(25)],
    [null, t.scopeAll, t.scopeAllAria],
  ];
  return (
    <div role="radiogroup" aria-label={t.scopeAria} className={SEG}>
      {scopes.map(([limit, text, name]) => (
        <button
          key={text}
          type="button"
          role="radio"
          aria-checked={value === limit}
          aria-label={name}
          onClick={() => onChange(limit)}
          className={cx(segItem(value === limit), "min-w-10")}
        >
          {text}
        </button>
      ))}
    </div>
  );
}

// The tables a report of the chosen scope is written from, read from the database without any model call.
function SourceDataDrawer({ api, limit, onLimit, onClose }: {
  api: Api;
  limit: number | null;
  onLimit: (limit: number | null) => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const [answer, setAnswer] = useState<{ limit: number | null; data?: ReportData; error?: string } | null>(null);
  useEffect(() => {
    let current = true; // the answer of a scope no longer shown is dropped
    api.reportData(limit).then(
      (data) => current && setAnswer({ limit, data }),
      (exc) => current && setAnswer({ limit, error: (exc as Error).message }),
    );
    return () => {
      current = false;
    };
  }, [api, limit]);
  const shown = answer !== null && answer.limit === limit ? answer : null;
  const data = shown?.data;
  return (
    <Drawer title={t.sourceData} onClose={onClose}>
      <div className="grid gap-4">
        <div className="flex flex-wrap items-center gap-2.5">
          <span className="text-[14px] font-medium text-ink-2">{t.scopeLabel}</span>
          <ScopePicker value={limit} onChange={onLimit} />
        </div>
        {shown?.error !== undefined && <Notice tone="bad">{t.sourceDataError} {shown.error}</Notice>}
        {shown === null && <p role="status" className="flex items-center gap-2 text-ink-3"><Spinner />{t.sourceDataLoading}</p>}
        {data && data.scope.invoice_count === 0 && <Notice>{t.emptyScopeNotice}</Notice>}
        {data && data.scope.invoice_count > 0 && data.tables.map((tbl) => (
          <section key={tbl.key} className="grid min-w-0 gap-1.5">
            <h3 className="text-[15px] font-semibold">{tbl.title}</h3>
            <ResultTable columns={tbl.columns} rows={tbl.rows} flag={quantityFlag(tbl, t.ocrSuspectQty)} />
          </section>
        ))}
      </div>
    </Drawer>
  );
}

export default function Node3Page({ api, endpoints, go, onBusy }: {
  api: Api;
  endpoints: Endpoint[];
  go: (page: PageId) => void;
  onBusy?: (busy: boolean) => void;
}) {
  const { t } = useI18n();
  const [selected, setSelected] = useState<string[]>(() => defaultTarget(endpoints));
  const [request, setRequest] = useState("");
  const [limit, setLimit] = useState<number | null>(10);
  const [round, setRound] = useState<Round | null>(null);
  const [refChoice, setRefChoice] = useState<string | null>(null);
  const [view, setView] = useState<string | null>(null);
  const [showData, setShowData] = useState(false);
  const latest = useRef(0);
  const busy = round !== null && round.order.some((id) => !round.answers[id].result && !round.answers[id].error);
  useEffect(() => onBusy?.(busy), [busy, onBusy]); // the sidebar marks pages with running work
  const now = useNow(busy);

  const colors = endpointColors(endpoints);
  const byId = new Map(endpoints.map((e) => [e.endpoint_id, e]));
  const order = selected.filter((id) => byId.get(id)?.status !== "down").slice(0, MAX_ENDPOINTS);

  function run(text: string, started: number) {
    const value = text.trim();
    if (!value || order.length === 0) return;
    const id = ++latest.current;
    setRequest(value);
    setRefChoice(null);
    setView(null);
    setRound({ request: value, order, answers: Object.fromEntries(order.map((e) => [e, { started }])) });
    const settle = (endpointId: string, answer: Partial<Answer>) => setRound((current) => (
      current && latest.current === id
        ? { ...current, answers: { ...current.answers, [endpointId]: { ...current.answers[endpointId], ...answer } } }
        : current));
    for (const endpointId of order) {
      api.report(endpointId, value, limit).then(
        (result) => settle(endpointId, { result }),
        (exc) => settle(endpointId, { error: runError(exc, t) }),
      );
    }
  }

  if (endpoints.length === 0) return <><PageHead title={t.pageNode3} /><NeedEndpoint what="Node 3" onGo={() => go("endpoints")} /></>;

  const results = round ? round.order.flatMap((id) => {
    const result = round.answers[id].result;
    const endpoint = byId.get(id);
    return result && endpoint ? [{ endpoint, result }] : [];
  }) : [];
  const first = results[0]?.result;
  const empty = first !== undefined && first.scope.invoice_count === 0;
  const kpis = first?.tables.find((tbl) => tbl.key === "kpis");
  const roundEndpoints = round ? round.order.map((id) => byId.get(id)).filter((e): e is Endpoint => Boolean(e)) : [];
  const referenceId = roundEndpoints.length >= 2
    ? (refChoice && roundEndpoints.some((e) => e.endpoint_id === refChoice) ? refChoice : roundEndpoints[0].endpoint_id)
    : null;
  const refEndpoint = referenceId ? byId.get(referenceId) : undefined;
  const refResult = referenceId ? results.find((r) => r.endpoint.endpoint_id === referenceId)?.result : undefined;
  const viewId = view && results.some((r) => r.endpoint.endpoint_id === view) ? view : results[0]?.endpoint.endpoint_id;
  const shown = results.find((r) => r.endpoint.endpoint_id === viewId)?.result;
  const tables = shown ? Object.fromEntries(shown.tables.map((tbl) => [tbl.key, tbl])) : {};
  const others = referenceId ? results.filter((r) => r.endpoint.endpoint_id !== referenceId) : [];

  return (
    <>
      <PageHead title={t.pageNode3} />

      <section aria-label={t.reportSectionAria} className="grid gap-3.5">
        <form
          onSubmit={(event) => {
            event.preventDefault();
            run(request, Date.now());
          }}
          className="rounded-2xl border-[1.5px] border-edge bg-surface px-5 py-4 focus-within:border-brand focus-within:ring-3 focus-within:ring-brand/15 max-sm:px-4"
        >
          <label htmlFor="report-request" className="sr-only">{t.reportInputLabel}</label>
          <textarea
            id="report-request"
            rows={2}
            maxLength={500}
            value={request}
            onChange={(e) => setRequest(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                run(request, Date.now());
              }
            }}
            placeholder={t.reportPlaceholder}
            className="block min-h-[54px] w-full resize-none bg-transparent text-[18px] font-medium leading-snug outline-none placeholder:font-normal placeholder:text-ink-3"
          />
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2.5 pt-2.5">
            <span className="text-[14px] font-medium text-ink-2 sm:w-[72px] max-sm:w-full">{t.scopeLabel}</span>
            <ScopePicker value={limit} onChange={setLimit} />
            <button type="button" onClick={() => setShowData(true)} className="inline-flex min-h-[34px] items-center gap-1.5 rounded-[9px] px-2 text-[14px] font-medium text-brand hover:bg-brand-soft">
              <Database aria-hidden className="size-4" /> {t.sourceData}
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2.5 pt-2.5">
            <span className="text-[14px] font-medium text-ink-2 sm:w-[72px] max-sm:w-full">{t.selectLlm}</span>
            <EndpointChips
              endpoints={endpoints}
              selected={selected}
              onToggle={(id) => setSelected((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id].slice(-MAX_ENDPOINTS)))}
            />
            <Button type="submit" icon={Play} loading={busy} disabled={busy || !request.trim() || order.length === 0} className="ml-auto min-w-[132px] max-sm:w-full">
              {busy ? t.generatingBtn : t.generateReportBtn}
            </Button>
          </div>
        </form>
        <div className="flex flex-wrap items-center gap-2" role="group" aria-label={t.samplePromptsLabel}>
          <span className="text-[14px] font-medium text-ink-2 max-sm:w-full">{t.samplePromptsLabel}</span>
          {t.sampleReports.map((s) => (
            <button
              key={s.short}
              type="button"
              title={s.text}
              disabled={busy}
              onClick={() => run(s.text, Date.now())}
              className={cx(
                "min-h-[34px] rounded-[9px] border px-2.5 text-left text-[14px] disabled:opacity-60",
                round?.request === s.text ? "border-brand bg-brand-soft font-medium text-brand" : "border-line bg-surface text-ink-2 enabled:hover:border-brand enabled:hover:text-brand",
              )}
            >
              {s.short}
            </button>
          ))}
        </div>
      </section>

      {round && (
        <section aria-label={t.resultsPanel} className="grid gap-4">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
            <h2 className={H2}>{t.resultsPanel}</h2>
            <span className="min-w-0 text-[15.5px] text-ink-2">“{round.request}”</span>
            {referenceId && (
              <span className="ml-auto">
                <ReferencePicker
                  options={roundEndpoints.map((e) => ({ id: e.endpoint_id, name: e.name }))}
                  value={referenceId}
                  onChange={setRefChoice}
                  colors={colors}
                />
              </span>
            )}
          </div>
          {empty ? (
            <Notice tone="info">{t.emptyScopeNotice}</Notice>
          ) : (
            <>
              {kpis && <Totals table={kpis} />}
              <div className="grid gap-4 [grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr))]">
                {round.order.map((id) => {
                  const endpoint = byId.get(id);
                  return endpoint ? (
                    <Column
                      key={id}
                      endpoint={endpoint}
                      color={colors[id]}
                      answer={round.answers[id]}
                      base={refResult}
                      viewing={id === viewId}
                      onView={() => setView(id)}
                      now={now}
                    />
                  ) : null;
                })}
              </div>
              {shown && drawn(shown).length > 0 && (
                <div className="grid gap-3">
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
                    <h2 className={H2}>{t.dashboardHeading}</h2>
                    {results.length > 1 && (
                      <div role="radiogroup" aria-label={t.dashboardPickerAria} className={SEG}>
                        {results.map(({ endpoint }) => (
                          <button
                            key={endpoint.endpoint_id}
                            type="button"
                            role="radio"
                            aria-checked={endpoint.endpoint_id === viewId}
                            aria-label={t.dashboardOf(endpoint.name)}
                            onClick={() => setView(endpoint.endpoint_id)}
                            className={segItem(endpoint.endpoint_id === viewId)}
                          >
                            {endpoint.name}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                  <div className="grid gap-4 [grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr))]">
                    {drawn(shown).map((c) => (
                      <figure key={`${c.table}-${c.type}-${c.value}`} className={cx(PANEL, "m-0 grid content-start gap-3.5 px-5 pb-4 pt-4")}>
                        <figcaption className="text-[15px] font-semibold">{c.title}</figcaption>
                        <Chart spec={c} table={tables[c.table]} />
                      </figure>
                    ))}
                  </div>
                </div>
              )}
              {refResult && refEndpoint && others.length > 0 && !busy && (
                <Compare base={{ endpoint: refEndpoint, result: refResult }} others={others} colors={colors} />
              )}
            </>
          )}
        </section>
      )}

      {showData && <SourceDataDrawer api={api} limit={limit} onLimit={setLimit} onClose={() => setShowData(false)} />}
    </>
  );
}
