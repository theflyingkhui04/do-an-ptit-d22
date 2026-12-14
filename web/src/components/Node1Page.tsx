"use client";

import { CheckCircle2, ChevronRight, Circle, FileImage, ImageUp, Play, ScrollText, XCircle } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import InvoiceDetail from "@/components/Invoice";
import JobLogDrawer, { type LogPart } from "@/components/JobLogDrawer";
import type { PageId } from "@/components/Console";
import { Speed, Summary, Verdict } from "@/components/Summary";
import {
  Button,
  CodeBlock,
  CopyButton,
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
  SEG,
  Spinner,
  cx,
  defaultTarget,
  endpointColors,
  segItem,
  useNow,
} from "@/components/ui";
import {
  ApiError,
  FINAL_JOB_STATUSES,
  isRefusal,
  type Api,
  type Endpoint,
  type InvoiceDetail as Detail,
  type InvoicePayload,
  type InvoiceRow,
  type Job,
  type JobEvent,
  type RunReport,
} from "@/lib/api";
import { KEY_FIELDS_BY_LANG, describeField, fieldText, isEmptyValue, leafFields, sameValue, type FieldValue } from "@/lib/fields";
import { formatMoney, formatMs, formatNumber } from "@/lib/format";
import { useI18n, type Dict, type Lang } from "@/lib/i18n";
import { durationText, endpointState, ocrState, silentLine, systemState, type PartState } from "@/lib/liveness";
import { SAMPLES } from "@/lib/official";

const MAX_BYTES = 10 * 1024 * 1024;
const STRONG_FIELDS = ["seller.name", "totals.total_amount.value"]; // what the eye looks for first on a receipt
const ICON_BUTTON = "grid size-8 shrink-0 place-items-center rounded-[9px] text-ink-3 hover:bg-sunken hover:text-brand";
const TONE_TEXT: Record<PartState["tone"], string> = { good: "text-good", warn: "text-warn", bad: "text-bad", idle: "text-ink-3" };

function uploadError(exc: unknown, t: Dict): string {
  if (exc instanceof ApiError) {
    if (exc.status === 413) return t.errTooLarge;
    if (exc.status === 415) return t.errInvalidType;
    if (exc.status === 429) return t.errRateLimit;
    return exc.message;
  }
  return (exc as Error).message;
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

function LiveState({ state, small }: { state: PartState; small?: boolean }) {
  const Icon = state.tone === "bad" ? XCircle : state.tone === "good" ? CheckCircle2 : Circle;
  return (
    <span className={cx("inline-flex items-center gap-1.5 font-medium", small ? "text-[13px]" : "text-[13.5px]", TONE_TEXT[state.tone])}>
      {state.busy && state.tone !== "bad" ? <Spinner className="size-3.5" /> : <Icon aria-hidden className="size-3.5" />}
      {state.text}
    </span>
  );
}

function RunHead({ id, name, color, report, state, onLog }: {
  id: string;
  name: string;
  color: string;
  report?: RunReport;
  state: PartState;
  onLog: () => void;
}) {
  const { lang, t } = useI18n();
  return (
    <div className="@container grid min-w-0 gap-1 text-left font-normal" data-testid={`run-${id}`}>
      <div className="flex items-center gap-2">
        <Dot color={color} />
        <b className="truncate text-[15.5px] font-bold">{name}</b>
        <button type="button" onClick={onLog} aria-label={t.viewLogAria(name)} title={t.viewLogAria(name)} className={cx(ICON_BUTTON, "-my-1 ml-auto")}>
          <ScrollText aria-hidden className="size-[18px]" />
        </button>
      </div>
      <LiveState state={state} />
      {report?.valid && (
        <div className="num grid gap-x-3 gap-y-0.5 text-[13px] text-ink-2 @min-[180px]:flex @min-[180px]:flex-wrap">
          <span>TTFT <b className="text-ink">{formatMs(report.ttft_ms, lang)}</b></span>
          <span>TPOT <b className="text-ink">{formatMs(report.tpot_ms, lang)}</b></span>
          <span><b className="text-ink">{formatNumber(report.completion_tokens, lang)}</b> token</span>
        </div>
      )}
      {report && !report.valid && <p className="line-clamp-3 text-[13px] text-bad" title={report.error ?? undefined}>{report.error}</p>}
    </div>
  );
}

// One endpoint's extraction as JSON.
function JsonCard({ name, color, payload, failed, stored }: {
  name: string;
  color: string;
  payload?: InvoicePayload | null;
  failed: boolean;
  stored: boolean;
}) {
  const { t } = useI18n();
  const text = payload ? JSON.stringify(payload, null, 2) : null;
  return (
    <article aria-label={t.jsonOf(name)} className="grid min-w-0 content-start">
      <header className="flex min-h-[42px] items-center gap-2 pb-1.5">
        <Dot color={color} />
        <b className="truncate">{name}</b>
        {stored && <span className="whitespace-nowrap text-[13px] text-ink-3">{t.savedMark}</span>}
        {text && <span className="ml-auto flex"><CopyButton text={text} label={t.copyJsonOf(name)} caption={t.copy} /></span>}
      </header>
      {text ? (
        <pre tabIndex={0} className="max-h-[calc(62vh/var(--z,1))] overflow-auto whitespace-pre rounded-[10px] bg-sunken px-3.5 py-3 font-mono text-[13px] leading-relaxed">{text}</pre>
      ) : (
        <p className={cx("rounded-[10px] bg-sunken px-3.5 py-3 text-ink-3", failed && "italic")}>{failed ? t.noResultCell : "—"}</p>
      )}
    </article>
  );
}

interface PairComparison {
  endpointId: string;
  name: string;
  equalFields: number | null;
  totalFields: number | null;
  differingPaths: string[];
  tpotMs: number | null | undefined;
}

// the first four fields in the reader's words, and how many more
function fieldNames(paths: string[], lang: Lang): [string[], number] {
  const named = paths.slice(0, 4).map((path) => {
    const { group, label } = describeField(path, lang);
    return `${group} · ${label.toLowerCase()}`;
  });
  return [named, Math.max(0, paths.length - 4)];
}

function SavedInvoices({ api, refresh }: { api: Api; refresh: number }) {
  const { lang, t } = useI18n();
  const [rows, setRows] = useState<InvoiceRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<Detail | null>(null);

  useEffect(() => {
    let alive = true;
    api.invoices().then(
      ({ invoices }) => alive && setRows(invoices),
      (exc) => alive && setError((exc as Error).message),
    );
    return () => {
      alive = false;
    };
  }, [api, refresh]);

  return (
    <section aria-label={t.savedInvoicesTitle} className={cx(PANEL, "overflow-hidden")}>
      <header className="flex items-center gap-2.5 px-5 pb-1.5 pt-4">
        <h2 className={H2}>{t.savedInvoicesTitle}</h2>
        {rows && <span className="num rounded-[7px] bg-sunken px-2 text-[13.5px] leading-6 text-ink-2">{rows.length}</span>}
      </header>
      {error && <div className="px-5 py-2"><Notice tone="bad">{error}</Notice></div>}
      {rows && rows.length === 0 && <p className="px-5 pb-5 pt-1 text-ink-3">{t.noSavedInvoices}</p>}
      {rows && rows.length > 0 && (
        <div className="max-h-[440px] overflow-auto">
          <table className="w-full min-w-[720px] text-left text-[14.5px]">
            <thead className="sticky top-0 z-[1] bg-surface text-[13.5px] text-ink-2 shadow-[0_1px_0_var(--line)]">
              <tr>
                <th className="px-5 py-2 font-medium">{t.colStore}</th>
                <th className="px-3 py-2 font-medium">{t.colDate}</th>
                <th className="px-3 py-2 text-right font-medium">{t.colTotal}</th>
                <th className="px-3 py-2 text-right font-medium">{t.colItems}</th>
                <th className="py-2 pl-8 pr-3 font-medium">{t.colSource}</th>
                <th className="px-5 py-2 font-medium">{t.colExtractedBy}</th>
              </tr>
            </thead>
            <tbody className="num">
              {rows.map((row) => (
                <tr
                  key={row.invoice_id}
                  className={cx("cursor-pointer border-b border-line last:border-0 hover:bg-brand-soft", open?.invoice_id === row.invoice_id && "bg-brand-soft")}
                  onClick={() => api.invoice(row.invoice_id).then(setOpen, (exc) => setError((exc as Error).message))}
                >
                  <td className="px-5 py-2.5 font-medium">{row.seller_name ?? "—"}</td>
                  <td className="whitespace-nowrap px-3 py-2.5">{row.issued_date ?? "—"}</td>
                  <td className="whitespace-nowrap px-3 py-2.5 text-right font-medium">{formatMoney(row.total_amount_value, row.total_amount_currency, lang)}</td>
                  <td className="px-3 py-2.5 text-right">{row.item_count}</td>
                  <td className="whitespace-nowrap py-2 pl-8 pr-3">{row.source === "upload" ? <Pill tone="idle">{t.sourceUpload}</Pill> : t.sourceDevset}</td>
                  <td className="px-5 py-2.5 text-ink-2">{row.lane ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {open && (
        <Drawer
          title={open.payload.seller?.name ?? open.invoice_id}
          aside={open.lane && <span className="min-w-0 truncate text-[13.5px] text-ink-2">{open.lane}</span>}
          onClose={() => setOpen(null)}
          footer={<Button variant="ghost" onClick={() => setOpen(null)}>{t.close}</Button>}
        >
          <div className="-mx-6 -my-5 grid min-h-full content-start gap-5 bg-sunken px-6 py-5">
            {open.image_url && (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={open.image_url} alt={t.invoiceImageAlt} className="mx-auto max-h-[300px] rounded-xl object-contain" />
            )}
            <div className="paper"><div className="sheet px-6 pt-6"><InvoiceDetail invoice={open.payload} /></div></div>
          </div>
        </Drawer>
      )}
    </section>
  );
}

type StepState = "wait" | "run" | "ok" | "err";

export default function Node1Page({ api, endpoints, pollMs, go, onBusy }: {
  api: Api;
  endpoints: Endpoint[];
  pollMs: number;
  go: (page: PageId) => void;
  onBusy?: (busy: boolean) => void;
}) {
  const { lang, t } = useI18n();
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [selected, setSelected] = useState<string[]>(() => defaultTarget(endpoints));
  const [job, setJob] = useState<Job | null>(null);
  const [refChoice, setRefChoice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => onBusy?.(busy), [busy, onBusy]); // the sidebar marks pages with running work
  const [dragging, setDragging] = useState(false);
  const [view, setView] = useState<"key" | "all" | "json">("key");
  const [refresh, setRefresh] = useState(0);
  const [logPart, setLogPart] = useState<string | null>(null);
  const [webLines, setWebLines] = useState<JobEvent[]>([]);
  const [lostSince, setLostSince] = useState<number | null>(null);
  const [clock, setClock] = useState({ server: 0, client: 0 });
  const clockRef = useRef(clock);
  const alive = useRef(true);
  const nowMs = useNow(busy);
  const closeLog = useCallback(() => setLogPart(null), []);

  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  const choose = useCallback((chosen: File | null) => {
    setJob(null);
    setRefChoice(null);
    setError(null);
    if (chosen && !["image/jpeg", "image/png"].includes(chosen.type)) {
      setError(t.errInvalidType);
      return;
    }
    if (chosen && chosen.size > MAX_BYTES) {
      setError(t.errTooLarge);
      return;
    }
    setFile(chosen);
    setPreview((old) => {
      if (old) URL.revokeObjectURL?.(old);
      return chosen && typeof URL.createObjectURL === "function" ? URL.createObjectURL(chosen) : null;
    });
  }, [t]);

  async function pickSample(sample: (typeof SAMPLES)[number]) {
    try {
      const response = await fetch(sample.file);
      const blob = await response.blob();
      choose(new File([blob], `${sample.id}.jpg`, { type: "image/jpeg" }));
    } catch {
      setError(t.errSampleLoad);
    }
  }

  function addWebLine(level: JobEvent["level"], msg: string, key?: string) {
    const { server, client } = clockRef.current;
    const timestamp = server ? server + (Date.now() - client) / 1000 : Date.now() / 1000;
    setWebLines((lines) => [...lines.filter((line) => !key || line.key !== key), { t: timestamp, src: "web", level, msg, key }]);
  }

  async function run() {
    if (!file || selected.length === 0) return;
    setBusy(true);
    setError(null);
    setJob(null);
    setRefChoice(null);
    setWebLines([]);
    setLostSince(null);
    setView((current) => (current === "json" ? "key" : current)); // the live state of a run is in the table
    let jobId: string;
    try {
      ({ job_id: jobId } = await api.upload(file, selected));
    } catch (exc) {
      setError(uploadError(exc, t));
      setBusy(false);
      return;
    }
    let lost: number | null = null;
    let tries = 0;
    try {
      for (;;) {
        let current: Job;
        try {
          current = await api.job(jobId);
        } catch (exc) {
          if (isRefusal(exc)) throw exc;
          if (!alive.current) return;
          lost ??= Date.now();
          tries += 1;
          setLostSince(lost);
          addWebLine("error", t.logLostBackend(tries, durationText((Date.now() - lost) / 1000, lang)), "lost");
          await sleep(pollMs * 3);
          continue;
        }
        if (!alive.current) return;
        if (lost !== null) {
          addWebLine("ok", t.logReconnected(durationText((Date.now() - lost) / 1000, lang)));
          lost = null;
          tries = 0;
          setLostSince(null);
        }
        clockRef.current = { server: current.server_time ?? Date.now() / 1000, client: Date.now() };
        setClock(clockRef.current);
        setJob(current);
        if (FINAL_JOB_STATUSES.includes(current.status)) {
          if (current.status === "done") setRefresh((n) => n + 1);
          break;
        }
        await sleep(pollMs);
      }
    } catch (exc) {
      setError(uploadError(exc, t));
    } finally {
      if (alive.current) setBusy(false);
    }
  }

  if (endpoints.length === 0) return <><PageHead title={t.pageNode1} /><NeedEndpoint what="Node 1" onGo={() => go("endpoints")} /></>;

  const colors = endpointColors(endpoints);
  const result = job?.result;
  const runs = result?.runs ?? {};
  const rawColumns = result?.endpoints ?? [];
  const validRef = (id: string | null | undefined) => (id && rawColumns.some((c) => c.endpoint_id === id) ? id : null);
  const referenceId = rawColumns.length >= 2
    ? (validRef(refChoice) ?? validRef(result?.baseline) ?? rawColumns[0]?.endpoint_id ?? null)
    : null;
  const columns = [...rawColumns].sort((a, b) =>
    Number(b.endpoint_id === referenceId) - Number(a.endpoint_id === referenceId));
  const nameOf = (id: string) => columns.find((c) => c.endpoint_id === id)?.name ?? endpoints.find((e) => e.endpoint_id === id)?.name ?? id;

  const serverNow = clock.server + Math.max(0, (nowMs - clock.client) / 1000);
  const events = result?.events ?? [];
  const lostFor = lostSince === null ? null : Math.max(0, (nowMs - lostSince) / 1000);
  const states: Record<string, PartState> = {};
  if (job) {
    states.system = systemState(job, lostFor, lang);
    states.ocr = ocrState(job, events, serverNow, lang);
    for (const c of columns) states[c.endpoint_id] = endpointState(job, events, c.endpoint_id, serverNow, lang);
  }
  const silent = ["ocr", ...columns.map((c) => c.endpoint_id)]
    .map((src) => (states[src] ? silentLine(src, states[src], serverNow, lang) : null))
    .filter((line): line is JobEvent => line !== null);
  const lines = [...events, ...webLines, ...silent].sort((a, b) => a.t - b.t);
  const issues = lines.filter((line) => line.level === "warn" || line.level === "error");

  const fields: Record<string, Map<string, FieldValue>> = {};
  for (const c of columns) {
    const payload = runs[c.endpoint_id]?.payload;
    if (payload) fields[c.endpoint_id] = new Map(leafFields(payload));
  }
  const allPaths: string[] = [];
  for (const c of columns) for (const path of fields[c.endpoint_id]?.keys() ?? []) if (!allPaths.includes(path)) allPaths.push(path);
  const showAll = view === "all" && allPaths.length > 0;
  const showJson = view === "json" && allPaths.length > 0;
  const keyFieldLabels = KEY_FIELDS_BY_LANG[lang];
  const paths = showAll ? allPaths : Object.keys(keyFieldLabels);
  const refFields = referenceId ? fields[referenceId] : undefined;
  const refRun = referenceId ? runs[referenceId] : undefined;

  const comparisons: PairComparison[] = [];
  if (referenceId && refRun?.valid) {
    for (const c of columns) {
      if (c.endpoint_id === referenceId) continue;
      const runReport = runs[c.endpoint_id];
      if (!runReport?.valid) continue;
      const mine = fields[c.endpoint_id];
      let equalFields: number | null = null;
      let totalFields: number | null = null;
      let differingPaths: string[] = [];
      if (mine && refFields) {
        const union = [...new Set([...mine.keys(), ...refFields.keys()])];
        differingPaths = union.filter((p) => !sameValue(mine.get(p), refFields.get(p)));
        totalFields = union.length;
        equalFields = union.length - differingPaths.length;
      } else if (referenceId === result?.baseline && runReport.total_fields !== null) {
        equalFields = runReport.equal_fields;
        totalFields = runReport.total_fields;
        differingPaths = runReport.differing_fields;
      }
      comparisons.push({
        endpointId: c.endpoint_id,
        name: c.name,
        equalFields,
        totalFields,
        differingPaths,
        tpotMs: runReport.tpot_ms,
      });
    }
  }
  const stored = result?.stored_endpoint ? runs[result.stored_endpoint] : undefined;
  const ungrounded = result?.grounding?.ungrounded_fields ?? [];
  const itemSum = result?.item_check?.invoice_sum; // null: the totals could not be checked
  const footer: [boolean, string][] = [];
  if (stored) footer.push([true, t.savedFrom(stored.name)]);
  if (result?.already_saved) footer.push([false, t.alreadySaved]);
  if (typeof itemSum === "boolean") footer.push([itemSum, itemSum ? t.invSumMatch : t.invSumMismatch]);
  if (ungrounded.length > 0) footer.push([false, t.ungroundedFieldsWarn(ungrounded.length, ...fieldNames(ungrounded, lang))]);
  const colorOf = (id: string) => colors[id] ?? "var(--ink-2)";

  const firstAt = (match: (line: JobEvent) => boolean) => events.find(match)?.t;
  const failedAt = job?.status === "failed" ? (job.error ?? "").split(":")[0] : null;
  const order = ["ocr", "node1", "saving", "done"];
  const reached = job ? order.indexOf(job.status === "failed" || job.status === "interrupted" ? (failedAt ?? "") : job.status) : -1;
  const stepState = (name: string): StepState => {
    if (failedAt === name) return "err";
    if (job?.status === "done") return "ok";
    const index = order.indexOf(name);
    if (reached > index) return "ok";
    if (reached === index && !failedAt) return "run";
    return "wait";
  };
  const saveStart = firstAt((l) => l.src === "system" && l.msg.startsWith("Lưu hoá đơn"));
  const saveEnd = firstAt((l) => l.src === "system" && l.msg.startsWith("Đã lưu"));
  const steps: { name: string; label: string; state: StepState; meta: string }[] = [
    { name: "ocr", label: t.stepOcr, state: stepState("ocr"), meta: "" },
    { name: "node1", label: t.stepNode1, state: Object.values(runs).length > 0 && !Object.values(runs).some((r) => r.valid) ? "err" : stepState("node1"), meta: "" },
    { name: "saving", label: t.stepSaving, state: stepState("saving"), meta: "" },
  ];
  const started: Record<string, number | undefined> = {
    ocr: firstAt((l) => l.src === "ocr"),
    node1: firstAt((l) => columns.some((c) => c.endpoint_id === l.src)),
    saving: saveStart,
  };
  for (const s of steps) {
    const ms = s.name === "saving" ? (saveStart && saveEnd ? (saveEnd - saveStart) * 1000 : undefined) : result?.timings_ms?.[s.name];
    if (s.state === "run" && started[s.name] !== undefined) s.meta = durationText(serverNow - started[s.name]!, lang);
    else if (ms !== undefined && s.state !== "wait") s.meta = formatMs(ms, lang);
  }

  const parts: LogPart[] = job ? [
    { id: "all", label: t.logAll },
    { id: "ocr", label: t.stepOcr, state: states.ocr },
    ...columns.map((c) => ({ id: c.endpoint_id, label: c.name, color: colors[c.endpoint_id], state: states[c.endpoint_id] })),
    { id: "system", label: t.logSystem, state: states.system },
  ] : [];

  const reading = busy && (!job || job.status === "queued" || job.status === "ocr");
  const waitingRun = !job && !busy;

  return (
    <>
      <PageHead title={t.pageNode1} />

      {/* tablet: photo and form side by side, the result below on the whole width */}
      <div className="grid items-start gap-5 md:grid-cols-[minmax(0,240px)_minmax(0,1fr)] lg:grid-rows-[auto_1fr] wide:grid-cols-[minmax(0,292px)_minmax(0,1fr)]">
        {/* the photo stays in view while its fields are read */}
        <div className="grid min-w-0 gap-3 lg:sticky lg:top-[82px] lg:row-span-2">
          <label
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              choose(e.dataTransfer.files?.[0] ?? null);
            }}
            className={cx(
              "group relative grid cursor-pointer place-items-center overflow-hidden rounded-2xl text-center has-[input:focus-visible]:outline-2 has-[input:focus-visible]:outline-offset-2 has-[input:focus-visible]:outline-brand",
              preview ? "bg-sunken" : "min-h-[180px] border-2 border-dashed p-5 md:min-h-[372px]",
              !preview && (dragging ? "border-brand bg-brand-soft" : "border-edge bg-surface hover:border-brand hover:bg-brand-soft"),
              preview && dragging && "ring-3 ring-brand",
            )}
          >
            {preview ? (
              <>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={preview} alt={t.selectedImageAlt} className="max-h-[300px] w-full object-contain md:max-h-[calc(74vh/var(--z,1))]" />
                {reading && <span aria-hidden className="scan" />}
                <span className="absolute bottom-2.5 right-2.5 inline-flex items-center gap-1.5 rounded-[9px] bg-surface/95 px-2.5 py-1 text-[13px] font-medium text-ink shadow-[0_1px_4px_rgb(0_0_0/0.2)] group-hover:text-brand">
                  <ImageUp aria-hidden className="size-4" /> {t.dropImage}
                </span>
              </>
            ) : (
              <span className="grid justify-items-center gap-2.5">
                <span className="grid size-14 place-items-center rounded-full bg-brand-soft group-hover:bg-surface">
                  <FileImage aria-hidden className="size-7 text-brand" strokeWidth={1.8} />
                </span>
                <b className="text-[16px] leading-snug">{t.dropImage}</b>
                <span className="text-[13.5px] text-ink-2">JPEG, PNG, ≤ 10 MB</span>
              </span>
            )}
            <input type="file" accept="image/jpeg,image/png" aria-label={t.imageInputAria} className="sr-only" onChange={(e) => choose(e.target.files?.[0] ?? null)} />
          </label>

          {result?.ocr?.text && (
            <details className={cx(PANEL, "group/ocr")}>
              <summary className="flex min-h-[46px] cursor-pointer list-none items-center gap-2 py-1.5 pl-4 pr-2 text-[14px] font-semibold leading-snug [&::-webkit-details-marker]:hidden">
                <ChevronRight aria-hidden className="size-4 shrink-0 text-ink-2 transition-transform group-open/ocr:rotate-90" />
                {t.ocrTextTitle(result.ocr.text.split("\n").length)}
                <button
                  type="button"
                  aria-label={t.viewOcrLog}
                  title={t.viewOcrLog}
                  onClick={(e) => {
                    e.preventDefault();
                    setLogPart("ocr");
                  }}
                  className={cx(ICON_BUTTON, "ml-auto")}
                >
                  <ScrollText aria-hidden className="size-[18px]" />
                </button>
              </summary>
              <div className="px-3 pb-3"><CodeBlock label={t.ocrTextLabel}>{result.ocr.text}</CodeBlock></div>
            </details>
          )}
        </div>

        <div className="contents">
          <section aria-label={t.inputPanel} className={cx(PANEL, "grid min-w-0 gap-4 p-5 max-sm:p-4")}>
            <div className="grid gap-2.5">
              <h2 className={cx(H2, "truncate")}>{file ? file.name : t.selectImage}</h2>
              <div className="grid gap-2 [grid-template-columns:repeat(auto-fill,minmax(min(100%,184px),1fr))]">
                {SAMPLES.map((s) => {
                  const on = file?.name === `${s.id}.jpg`;
                  return (
                    <button key={s.id} type="button" onClick={() => pickSample(s)}
                      className={cx("flex items-center gap-2.5 rounded-[11px] border-[1.5px] py-1 pl-1 pr-2.5 text-left text-[13px] leading-[1.35]",
                        on ? "border-brand bg-brand-soft font-medium text-ink" : "border-line text-ink-2 hover:border-edge hover:text-ink")}>
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img src={s.file} alt="" className="size-11 shrink-0 rounded-[8px] object-cover object-top" />
                      <span className="min-w-0">{s.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
            <div className="flex flex-wrap items-end gap-x-4 gap-y-3">
              <span className="-mb-1.5 w-full text-[14px] font-medium text-ink-2">{t.selectLlm}</span>
              <EndpointChips
                endpoints={endpoints}
                selected={selected}
                onToggle={(id) => setSelected((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id].slice(-6)))}
              />
              <Button icon={Play} loading={busy} disabled={!file || selected.length === 0 || busy} onClick={run} className="ml-auto min-w-[132px] max-sm:w-full">
                {busy ? t.runningBtn : t.startRun}
              </Button>
            </div>
            {error && <Notice tone="bad">{error}</Notice>}
          </section>

          <section aria-label={t.resultsPanel} className="paper min-w-0 md:col-span-2 lg:col-span-1 lg:col-start-2">
            <div className="sheet">
              <div className="flex items-start gap-x-4 px-5 pb-2 pt-4 max-sm:flex-wrap max-sm:items-center max-sm:gap-y-1.5 max-sm:px-4">
                <div className="flex min-h-[34px] min-w-0 grow flex-wrap items-center gap-x-5 gap-y-1 max-sm:contents">
                  <h2 className={cx(H2, "max-sm:grow")}>{t.resultsPanel}</h2>
                  {job && (
                    <ol aria-label={t.stepsAria} className="flex flex-wrap items-center gap-x-2 gap-y-1 max-sm:order-last max-sm:w-full max-sm:gap-x-3.5">
                      {steps.map((s, i) => (
                        <li key={s.name} className="flex items-center gap-2 whitespace-nowrap">
                          {i > 0 && <span aria-hidden className={cx("h-[1.5px] w-3 max-sm:hidden", s.state === "wait" ? "bg-line" : "bg-edge")} />}
                          <span className={cx("inline-flex items-center gap-1.5 text-[14px] font-medium",
                            s.state === "ok" ? "text-ink" : s.state === "run" ? "text-brand" : s.state === "err" ? "text-bad" : "text-ink-3")}>
                            {s.state === "run" ? <Spinner className="size-4" /> : s.state === "ok" ? <CheckCircle2 aria-hidden className="size-4 text-good" />
                              : s.state === "err" ? <XCircle aria-hidden className="size-4" /> : <Circle aria-hidden className="size-4" />}
                            {s.label}
                            {s.meta && <small className="num text-[13px] font-normal text-ink-2">{s.meta}</small>}
                          </span>
                        </li>
                      ))}
                    </ol>
                  )}
                </div>
                {job && (
                  <button type="button" onClick={() => setLogPart("all")} className="inline-flex min-h-[34px] shrink-0 items-center gap-1.5 rounded-[10px] border border-edge px-3 text-[14px] font-medium hover:border-brand hover:text-brand">
                    <ScrollText aria-hidden className="size-4" />
                    {t.viewLogsBtn}
                    {issues.length > 0 && (
                      <span aria-hidden className={cx("num grid min-w-5 place-items-center rounded-[6px] px-1.5 text-[12.5px]",
                        issues.some((l) => l.level === "error") ? "bg-bad-tint text-bad" : "bg-warn-tint text-warn")}>
                        {issues.length}
                      </span>
                    )}
                  </button>
                )}
              </div>

              {job && (allPaths.length > 0 || referenceId) && (
                <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 px-5 pb-2 max-sm:px-4">
                  {allPaths.length > 0 && (
                    <div role="group" aria-label={t.viewModeAria} className={cx(SEG, "max-sm:flex max-sm:w-full max-sm:[&>button]:grow")}>
                      {([["key", t.keyFieldsBtn], ["all", t.allFieldsBtn(allPaths.length)], ["json", t.jsonBtn]] as const).map(([value, label]) => (
                        <button key={value} type="button" aria-pressed={view === value} onClick={() => setView(value)} className={segItem(view === value)}>
                          {label}
                        </button>
                      ))}
                    </div>
                  )}
                  {referenceId && (
                    <ReferencePicker
                      options={rawColumns.map((c) => ({ id: c.endpoint_id, name: c.name }))}
                      value={referenceId}
                      onChange={setRefChoice}
                      colors={colors}
                    />
                  )}
                </div>
              )}

              {lostFor !== null && (
                <div className="px-5 py-1.5 max-sm:px-4">
                  <Notice tone="bad">{t.lostBackendNotice(durationText(lostFor, lang))}</Notice>
                </div>
              )}
              {job?.status === "failed" && (
                <div className="px-5 py-1.5 max-sm:px-4">
                  <Notice tone="bad">{t.failedStepPrefix} {job.error}</Notice>
                </div>
              )}
              {job?.status === "interrupted" && <div className="px-5 py-1.5 max-sm:px-4"><Notice tone="warn">{t.interruptedNotice}</Notice></div>}

              {!job ? (
                <>
                  {busy && lostFor === null && <p role="status" className="flex items-center gap-2 px-5 pb-2 text-ink-2 max-sm:px-4"><Spinner className="text-brand" />{t.uploadingImage}</p>}
                  {/* what will be read, before anything is: the field names with blank lines, like an unprinted receipt */}
                  <div aria-hidden={waitingRun || undefined} className="grid px-5 max-sm:px-4">
                    {Object.entries(keyFieldLabels).map(([path, label], i) => (
                      <div key={path} className="flex items-center gap-4 border-t border-line py-[11px] text-ink-3">
                        <span className="w-[152px] shrink-0">{label}</span>
                        <i className={cx("block h-2.5 rounded-[3px] bg-sunken", reading && "animate-pulse")} style={{ width: `${[44, 58, 34, 22, 14, 26, 62, 24][i % 8]}%` }} />
                      </div>
                    ))}
                  </div>
                </>
              ) : showJson ? (
                <div className="grid gap-3.5 px-5 py-2 max-sm:px-4 [grid-template-columns:repeat(auto-fit,minmax(min(100%,290px),1fr))]">
                  {columns.map((c) => (
                    <JsonCard
                      key={c.endpoint_id}
                      name={c.name}
                      color={colors[c.endpoint_id] ?? "var(--ink-2)"}
                      payload={runs[c.endpoint_id]?.payload}
                      failed={runs[c.endpoint_id]?.valid === false}
                      stored={result?.stored_endpoint === c.endpoint_id}
                    />
                  ))}
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table aria-label={t.comparisonTableAria} className="w-full table-fixed border-collapse text-left text-[14.5px]" style={{ minWidth: 130 + 168 * columns.length }}>
                    <thead>
                      <tr>
                        <th scope="col" className="w-[152px] pb-3 pl-5 pr-2 pt-2 align-top text-[13.5px] font-medium text-ink-2 max-sm:w-[130px] max-sm:pl-4">{t.fieldCol}</th>
                        {columns.map((c) => (
                          <th key={c.endpoint_id} scope="col" className="px-3 pb-3 pt-2 align-top last:pr-4">
                            <RunHead
                              id={c.endpoint_id}
                              name={c.name}
                              color={colors[c.endpoint_id] ?? "var(--ink-2)"}
                              report={runs[c.endpoint_id]}
                              state={states[c.endpoint_id]}
                              onLog={() => setLogPart(c.endpoint_id)}
                            />
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {paths.map((path, index) => {
                        const { group, label } = describeField(path, lang);
                        const newGroup = showAll && (index === 0 || describeField(paths[index - 1], lang).group !== group);
                        const strong = !showAll && STRONG_FIELDS.includes(path);
                        return [
                          newGroup && (
                            <tr key={`g-${group}`} className="border-t border-line">
                              <th scope="colgroup" colSpan={columns.length + 1} className="bg-sunken px-5 py-1.5 text-[13.5px] font-semibold max-sm:px-4">{group}</th>
                            </tr>
                          ),
                          <tr key={path} className="border-t border-line">
                            <th scope="row" className="py-2.5 pl-5 pr-2 align-top font-normal text-ink-2 max-sm:pl-4">{showAll ? label : keyFieldLabels[path]}</th>
                            {columns.map((c) => {
                              const mine = fields[c.endpoint_id];
                              if (!mine) {
                                const failed = runs[c.endpoint_id] && !runs[c.endpoint_id].valid;
                                return (
                                  <td key={c.endpoint_id} className="px-3 py-2.5 align-top text-ink-3 last:pr-4">
                                    {failed ? <i>{t.noResultCell}</i> : states[c.endpoint_id]?.busy
                                      ? <i aria-hidden className="mt-1.5 block h-2.5 w-3/5 animate-pulse rounded-[3px] bg-sunken" /> : "—"}
                                  </td>
                                );
                              }
                              const value = mine.get(path);
                              const differs = c.endpoint_id !== referenceId && refFields !== undefined && !sameValue(value, refFields.get(path));
                              return (
                                <td key={c.endpoint_id} title={differs ? t.diffTooltip : undefined}
                                  className={cx("num px-3 py-2.5 align-top [overflow-wrap:anywhere] last:pr-4", strong && "text-[15.5px] font-bold", differs && "bg-warn-tint font-semibold text-warn")}>
                                  {isEmptyValue(value) ? <span className="font-normal italic text-ink-3">{t.emptyValue}</span> : fieldText(value, lang)}
                                </td>
                              );
                            })}
                          </tr>,
                        ];
                      })}
                    </tbody>
                  </table>
                  {allPaths.length > 0 && (
                    <div className="border-t border-line px-5 pb-1 pt-3 max-sm:px-4">
                      {showAll ? (
                        <Button variant="ghost" onClick={() => setView("key")}>{t.collapseFields}</Button>
                      ) : (
                        <Button variant="ghost" onClick={() => setView("all")}>{t.expandFields(allPaths.length)}</Button>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>
        </div>
      </div>

      {(comparisons.length > 0 || footer.length > 0) && (
        <Summary
          refName={referenceId ? nameOf(referenceId) : null}
          columns={[t.colData, t.colSpeed]}
          rows={comparisons.map((cmp) => ({
            id: cmp.endpointId,
            name: cmp.name,
            color: colorOf(cmp.endpointId),
            cells: [
              cmp.equalFields === null || cmp.totalFields === null ? <span key="data" className="text-ink-3">{t.insufficientMetrics}</span> : (
                <div key="data">
                  <Verdict ok={cmp.differingPaths.length === 0}>{t.fieldsCount(cmp.equalFields, cmp.totalFields)}</Verdict>
                  {cmp.differingPaths.length > 0 && <p className="mt-1.5 text-[13.5px] text-warn">{t.differsAt(...fieldNames(cmp.differingPaths, lang))}</p>}
                </div>
              ),
              <Speed
                key="speed"
                mine={{ name: cmp.name, color: colorOf(cmp.endpointId), tpotMs: cmp.tpotMs }}
                base={{ name: nameOf(referenceId!), color: colorOf(referenceId!), tpotMs: refRun?.tpot_ms }}
              />,
            ],
          }))}
          footer={footer.length > 0 && footer.map(([ok, text]) => <Verdict key={text} ok={ok} wrap>{text}</Verdict>)}
        />
      )}

      <SavedInvoices api={api} refresh={refresh} />

      {logPart !== null && job && (
        <JobLogDrawer
          lines={lines}
          parts={parts}
          part={logPart}
          onPart={setLogPart}
          onClose={closeLog}
          sourceLabel={(src) => (src === "system" || src === "web" ? t.logSystem : src === "ocr" ? t.stepOcr : nameOf(src))}
          sourceColor={(src) => (src === "ocr" ? "var(--step-1)" : colors[src])}
          elapsed={t.logLinesCount(lines.length)}
        />
      )}
    </>
  );
}
