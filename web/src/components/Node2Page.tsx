"use client";

import { ChevronRight, DatabaseZap, Play, ShieldCheck } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";

import type { PageId } from "@/components/Console";
import { Speed, Summary, Verdict } from "@/components/Summary";
import {
  Button,
  Dot,
  Drawer,
  EndpointChips,
  H2,
  NeedEndpoint,
  PANEL,
  PageHead,
  Pill,
  ReferencePicker,
  ResultTable,
  Spinner,
  SqlBlock,
  cx,
  defaultTarget,
  endpointColors,
  secondsSince,
  useNow,
} from "@/components/ui";
import { ApiError, type Api, type Endpoint, type QuestionResult } from "@/lib/api";
import { formatMs, formatNumber } from "@/lib/format";
import { useI18n, type Dict } from "@/lib/i18n";
import { VIEWS, getQuestions } from "@/lib/views";

const MAX_ENDPOINTS = 6;

interface Answer {
  started: number;
  result?: QuestionResult;
  error?: string;
}

interface Round {
  question: string;
  order: string[];
  answers: Record<string, Answer>;
}

function askError(exc: unknown, t: Dict): string {
  if (exc instanceof ApiError && exc.status === 429) return t.errRateLimit;
  return (exc as Error).message;
}

const firstSql = (r: QuestionResult) => r.calls.find((c) => c.step === "node2");
const totalMs = (r: QuestionResult) => r.calls.reduce((sum, c) => sum + (c.wall_ms ?? c.latency_ms ?? 0), 0);
const sameRow = (a: unknown[] | undefined, b: unknown[] | undefined) => JSON.stringify(a) === JSON.stringify(b);

function differentRows(r: QuestionResult, base: QuestionResult | undefined): Set<number> | null {
  if (!base || base === r || r.status !== "ok" || base.status !== "ok") return null;
  const rows = new Set<number>();
  r.rows.forEach((row, i) => {
    if (!sameRow(row, base.rows[i])) rows.add(i);
  });
  return rows;
}

function StatusPill({ answer, now }: { answer: Answer; now: number }) {
  const { t } = useI18n();
  if (answer.error) return <Pill tone="bad">{t.statusError}</Pill>;
  const r = answer.result;
  if (!r) return <Pill tone="idle"><Spinner className="size-3.5" />{t.statusAsking(secondsSince(answer.started, now))}</Pill>;
  if (r.status === "ok") return <Pill tone="good">{t.statusAnswered}</Pill>;
  if (r.status === "no_data") return <Pill tone="idle">{t.statusNoData}</Pill>;
  return <Pill tone="bad">{t.statusBlocked}</Pill>;
}

function Stats({ result }: { result: QuestionResult }) {
  const { lang, t } = useI18n();
  const first = firstSql(result);
  const cells: [string, string][] = [
    [t.statLatency, formatMs(totalMs(result), lang)],
    ["TTFT", formatMs(first?.ttft_ms, lang)],
    ["TPOT", formatMs(first?.tpot_ms, lang)],
    [t.statTokens, formatNumber(first?.completion_tokens, lang)],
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

function SqlDetails({ result }: { result: QuestionResult }) {
  const { t } = useI18n();
  const blocked = result.status === "error";
  const [open, setOpen] = useState(blocked);
  if (!result.sql) return null;
  return (
    <details open={open}>
      <summary
        onClick={(event) => {
          event.preventDefault();
          setOpen(!open);
        }}
        className="flex min-h-[34px] cursor-pointer list-none items-center gap-2 text-[14px] font-medium text-ink-2 hover:text-ink [&::-webkit-details-marker]:hidden"
      >
        <ChevronRight aria-hidden className={cx("size-4 transition-transform", open && "rotate-90")} />
        <span>{t.sqlQuery}</span>
        {!blocked && (
          <span className="ml-auto inline-flex items-center gap-1.5 text-good"><ShieldCheck aria-hidden className="size-4" />{t.sqlValidated}</span>
        )}
      </summary>
      <div className="grid gap-2 pt-1.5">
        <SqlBlock sql={result.sql} />
        {result.first_error && <p className="text-[13px] text-ink-2">{t.sqlFirstError} <span className="font-mono [overflow-wrap:anywhere]">{result.first_error}</span></p>}
      </div>
    </details>
  );
}

function Column({ endpoint, color, answer, base, now }: {
  endpoint: Endpoint;
  color: string;
  answer: Answer;
  base?: QuestionResult;
  now: number;
}) {
  const { t } = useI18n();
  const r = answer.result;
  const diff = r ? differentRows(r, base) : null;
  const foreign = r?.foreign_words ?? [];
  const ungrounded = r?.ungrounded_numbers ?? [];
  let body: ReactNode;
  if (answer.error) {
    body = <p role="alert" className="text-[15px] text-bad">{answer.error}</p>;
  } else if (!r) {
    body = <p className="text-ink-3">{t.node2RunningText}</p>;
  } else {
    body = (
      <>
        {r.status === "error" ? (
          <p role="alert" className="min-h-[3em] text-[15px] text-bad [overflow-wrap:anywhere]">{r.error}</p>
        ) : r.answer ? (
          <p className="min-h-[3em] whitespace-pre-line text-[16.5px] font-medium leading-normal">{r.answer}</p>
        ) : (
          <p className="min-h-[3em] text-ink-3">
            {r.status === "no_data" ? t.node2NoDataText : t.node2NoAnswerText}
          </p>
        )}
        <Stats result={r} />
        {(r.repairs > 0 || foreign.length > 0 || ungrounded.length > 0) && (
          <div className="flex flex-wrap gap-1.5">
            {r.repairs > 0 && <Pill tone="warn">{t.sqlRepaired(r.repairs)}</Pill>}
            {foreign.length > 0 && <Pill tone="warn">{t.foreignWordsFlag(foreign.join(", "))}</Pill>}
            {ungrounded.length > 0 && <Pill tone="warn">{t.ungroundedNumbersFlag(ungrounded.join(", "))}</Pill>}
          </div>
        )}
        {r.status === "ok" && (
          <div className="grid gap-1.5">
            {diff && diff.size > 0 && <span className="text-[13.5px] font-medium text-warn">{t.diffRowsCount(diff.size)}</span>}
            <ResultTable columns={r.columns} rows={r.rows} differs={diff ? (i) => diff.has(i) : undefined} />
          </div>
        )}
        <SqlDetails result={r} />
      </>
    );
  }
  return (
    <article aria-label={endpoint.name} className={cx(PANEL, "grid content-start overflow-hidden")}>
      <header className="flex flex-wrap items-center gap-x-2.5 gap-y-1.5 px-5 pb-1 pt-4">
        <span className="flex min-w-0 items-center gap-2.5 text-[16px] font-bold"><Dot color={color} className="size-3" /><span className="truncate">{endpoint.name}</span></span>
        <span className="ml-auto"><StatusPill answer={answer} now={now} /></span>
      </header>
      <div className="grid min-w-0 gap-3 px-5 pb-4 pt-1.5">{body}</div>
    </article>
  );
}

function Compare({ base, others, colors }: {
  base: { endpoint: Endpoint; result: QuestionResult };
  others: { endpoint: Endpoint; result: QuestionResult }[];
  colors: Record<string, string>;
}) {
  const { t } = useI18n();
  const b = base.result;
  const verdict = (r: QuestionResult): ReactNode => {
    if (r.status === "error" || b.status === "error") {
      return r.status === b.status ? <Verdict ok>{t.bothBlocked}</Verdict> : <Verdict ok={false}>{t.differsRef}</Verdict>;
    }
    if (r.status === b.status && sameRow(r.rows as unknown[], b.rows as unknown[])) {
      return <Verdict ok>{r.rows.length ? t.rowsMatchDetail(r.rows.length) : t.bothEmptyDetail}</Verdict>;
    }
    const total = Math.max(r.rows.length, b.rows.length);
    const differ = Array.from({ length: total }, (_, i) => !sameRow(r.rows[i], b.rows[i])).filter(Boolean).length;
    return <Verdict ok={false}>{differ ? t.rowsDiffDetail(differ, total) : t.differsRef}</Verdict>;
  };
  const side = (endpoint: Endpoint, r: QuestionResult) => ({ name: endpoint.name, color: colors[endpoint.endpoint_id], tpotMs: firstSql(r)?.tpot_ms });
  return (
    <Summary
      refName={base.endpoint.name}
      columns={[t.colResult, t.colSpeed]}
      rows={others.map(({ endpoint, result: r }) => ({
        id: endpoint.endpoint_id,
        name: endpoint.name,
        color: colors[endpoint.endpoint_id],
        cells: [
          <span key="result" className="flex flex-wrap items-center gap-1.5">
            {verdict(r)}
            {r.repairs > 0 && <Pill tone="idle">{t.repairedNote(r.repairs)}</Pill>}
          </span>,
          <Speed key="speed" mine={side(endpoint, r)} base={side(base.endpoint, b)} />,
        ],
      }))}
    />
  );
}

function ViewsDrawer({ onClose }: { onClose: () => void }) {
  const { t } = useI18n();
  return (
    <Drawer title={t.dataSchemaTitle} onClose={onClose}>
      <div className="grid gap-4">
        {VIEWS.map((v) => (
          <section key={v.name} className="grid gap-1.5">
            <h3 className="text-[14px]">
              <code className="font-mono text-[14.5px] font-semibold">{v.name}</code>
            </h3>
            <div className="flex flex-wrap gap-1">
              {v.columns.map((c) => <code key={c} className="rounded-[6px] bg-sunken px-2 py-0.5 font-mono text-[13px] text-ink-2">{c}</code>)}
            </div>
          </section>
        ))}
      </div>
    </Drawer>
  );
}

export default function Node2Page({ api, endpoints, go, onBusy }: {
  api: Api;
  endpoints: Endpoint[];
  go: (page: PageId) => void;
  onBusy?: (busy: boolean) => void;
}) {
  const { lang, t } = useI18n();
  const [selected, setSelected] = useState<string[]>(() => defaultTarget(endpoints));
  const [question, setQuestion] = useState("");
  const [round, setRound] = useState<Round | null>(null);
  const [refChoice, setRefChoice] = useState<string | null>(null);
  const [views, setViews] = useState(false);
  const latest = useRef(0);
  const busy = round !== null && round.order.some((id) => !round.answers[id].result && !round.answers[id].error);
  useEffect(() => onBusy?.(busy), [busy, onBusy]); // the sidebar marks pages with running work
  const now = useNow(busy);

  const colors = endpointColors(endpoints);
  const byId = new Map(endpoints.map((e) => [e.endpoint_id, e]));
  const order = selected.filter((id) => byId.get(id)?.status !== "down").slice(0, MAX_ENDPOINTS);
  const questions = getQuestions(lang);

  function ask(text: string, started: number) {
    const q = text.trim();
    if (!q || order.length === 0) return;
    const id = ++latest.current;
    setQuestion(q);
    setRefChoice(null);
    setRound({ question: q, order, answers: Object.fromEntries(order.map((e) => [e, { started }])) });
    const settle = (endpointId: string, answer: Partial<Answer>) => setRound((current) => (
      current && latest.current === id
        ? { ...current, answers: { ...current.answers, [endpointId]: { ...current.answers[endpointId], ...answer } } }
        : current));
    for (const endpointId of order) {
      api.ask(q, endpointId).then(
        (result) => settle(endpointId, { result }),
        (exc) => settle(endpointId, { error: askError(exc, t) }),
      );
    }
  }

  const roundEndpoints = round ? round.order.map((id) => byId.get(id)).filter((e): e is Endpoint => Boolean(e)) : [];
  const referenceId = roundEndpoints.length >= 2
    ? (refChoice && roundEndpoints.some((e) => e.endpoint_id === refChoice) ? refChoice : roundEndpoints[0].endpoint_id)
    : null;
  const refEndpoint = referenceId ? byId.get(referenceId) : undefined;
  const refResult = round && referenceId ? round.answers[referenceId]?.result : undefined;
  const others = round && referenceId
    ? round.order.filter((id) => id !== referenceId).flatMap((id) => {
      const result = round.answers[id]?.result;
      const endpoint = byId.get(id);
      return result && endpoint ? [{ endpoint, result }] : [];
    })
    : [];

  if (endpoints.length === 0) return <><PageHead title={t.pageNode2} /><NeedEndpoint what="Node 2" onGo={() => go("endpoints")} /></>;

  return (
    <>
      <PageHead title={t.pageNode2} />

      <section aria-label={t.questionSectionAria} className="grid gap-3.5">
        <form
          onSubmit={(event) => {
            event.preventDefault();
            ask(question, Date.now());
          }}
          className="rounded-2xl border-[1.5px] border-edge bg-surface px-5 py-4 focus-within:border-brand focus-within:ring-3 focus-within:ring-brand/15 max-sm:px-4"
        >
          <label htmlFor="question" className="sr-only">{t.questionLabel}</label>
          <textarea
            id="question"
            rows={2}
            maxLength={300}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                ask(question, Date.now());
              }
            }}
            placeholder={t.questionPlaceholder}
            className="block min-h-[54px] w-full resize-none bg-transparent text-[18px] font-medium leading-snug outline-none placeholder:font-normal placeholder:text-ink-3"
          />
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2.5 pt-2.5">
            <span className="text-[14px] font-medium text-ink-2 max-sm:w-full">{t.selectLlm}</span>
            <EndpointChips
              endpoints={endpoints}
              selected={selected}
              onToggle={(id) => setSelected((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id].slice(-MAX_ENDPOINTS)))}
            />
            <Button type="submit" icon={Play} loading={busy} disabled={busy || !question.trim() || order.length === 0} className="ml-auto min-w-[132px] max-sm:w-full">
              {busy ? t.runningQueryBtn : t.runQueryBtn}
            </Button>
          </div>
        </form>
        <div className="flex flex-wrap items-start justify-between gap-x-5 gap-y-3">
          <div className="flex min-w-0 flex-[1_1_440px] flex-wrap items-center gap-2" aria-label={t.sampleQuestionsLabel} role="group">
            <span className="text-[14px] font-medium text-ink-2 max-sm:w-full">{t.sampleQuestionsLabel}</span>
            {questions.map((q) => (
              <button
                key={q.id}
                type="button"
                title={q.question}
                onClick={() => ask(q.question, Date.now())}
                disabled={busy}
                className={cx(
                  "min-h-[34px] rounded-[9px] border px-2.5 text-left text-[14px] disabled:opacity-60",
                  round?.question === q.question ? "border-brand bg-brand-soft font-medium text-brand" : "border-line bg-surface text-ink-2 enabled:hover:border-brand enabled:hover:text-brand",
                )}
              >
                <b className="mr-1.5 font-semibold opacity-70">{q.id}</b>{q.short}
              </button>
            ))}
          </div>
          <Button variant="ghost" icon={DatabaseZap} onClick={() => setViews(true)} className="min-h-[34px] px-3 text-[14px]">{t.dataSchemaBtn}</Button>
        </div>
      </section>

      {round && (
        <section aria-label={t.resultsPanel} className="grid gap-4">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
            <h2 className={H2}>{t.resultsPanel}</h2>
            <span className="min-w-0 text-[15.5px] text-ink-2">“{round.question}”</span>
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
                  now={now}
                />
              ) : null;
            })}
          </div>
          {refResult && refEndpoint && others.length > 0 && (
            <Compare base={{ endpoint: refEndpoint, result: refResult }} others={others} colors={colors} />
          )}
        </section>
      )}

      {views && <ViewsDrawer onClose={() => setViews(false)} />}
    </>
  );
}
