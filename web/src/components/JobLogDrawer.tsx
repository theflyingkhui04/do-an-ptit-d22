"use client";

import { Copy, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { clockTime, cx } from "@/components/ui";
import type { JobEvent } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { PartState } from "@/lib/liveness";

export interface LogPart {
  id: string;
  label: string;
  color?: string;
  state?: PartState;
}

const TONE: Record<string, string> = {
  good: "text-good", warn: "text-warn", bad: "text-bad", idle: "text-ink-3",
};
const LEVEL_ROW: Record<JobEvent["level"], string> = {
  info: "", ok: "", warn: "border-l-warn bg-warn-tint", error: "border-l-bad bg-bad-tint",
};
const LEVEL_TEXT: Record<JobEvent["level"], string> = {
  info: "text-ink", ok: "text-good", warn: "text-warn", error: "text-bad",
};

export const partOf = (src: string) => (src === "system" || src === "web" ? "system" : src);

export default function JobLogDrawer({ lines, parts, part, onPart, onClose, sourceLabel, sourceColor, elapsed }: {
  lines: JobEvent[];
  parts: LogPart[];
  part: string;
  onPart: (id: string) => void;
  onClose: () => void;
  sourceLabel: (src: string) => string;
  sourceColor: (src: string) => string | undefined;
  elapsed?: string;
}) {
  const { lang, t } = useI18n();
  const [onlyIssues, setOnlyIssues] = useState(false);
  const [follow, setFollow] = useState(true);
  const [copied, setCopied] = useState<string | null>(null);
  const list = useRef<HTMLOListElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    closeButton.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      opener?.focus?.();
    };
  }, [onClose]);

  const shown = (line: JobEvent) =>
    (part === "all" || partOf(line.src) === part) && (!onlyIssues || line.level === "warn" || line.level === "error");

  useEffect(() => {
    if (follow && list.current) list.current.scrollTop = list.current.scrollHeight;
  }, [lines, follow, part, onlyIssues]);

  async function copy() {
    const text = lines.filter(shown)
      .map((line) => `${clockTime(new Date(line.t * 1000), lang)} [${sourceLabel(line.src)}] ${line.msg}`).join("\n");
    try {
      await navigator.clipboard.writeText(text);
      setCopied(t.copied);
    } catch {
      setCopied(t.logCopyFailed);
    }
  }

  return (
    <>
      <div className="fixed inset-0 z-30 animate-fade-in bg-[rgb(14_22_38/0.42)]" onClick={onClose} aria-hidden />
      <aside
        role="dialog"
        aria-modal="true"
        aria-labelledby="job-log-title"
        className="fixed inset-y-0 right-0 z-40 flex w-full max-w-[640px] animate-slide-in flex-col bg-surface text-[14.5px] text-ink shadow-[-16px_0_48px_rgb(0_0_0/0.2)] sm:rounded-l-2xl"
      >
        <header className="flex items-center gap-2.5 px-6 pb-1 pt-4">
          <h2 id="job-log-title" className="text-[18px] font-bold">{t.logTitle}</h2>
          {elapsed && <span className="num text-[14px] text-ink-3">{elapsed}</span>}
          <button ref={closeButton} type="button" onClick={onClose} aria-label={t.closeLog} className="ml-auto grid size-9 place-items-center rounded-[10px] text-ink-2 hover:bg-sunken hover:text-ink">
            <X aria-hidden className="size-5" />
          </button>
        </header>

        <div className="flex flex-wrap gap-1.5 px-6 pt-2.5" role="group" aria-label={t.logFilterAria}>
          {parts.map((p) => (
            <button
              key={p.id}
              type="button"
              aria-pressed={part === p.id}
              onClick={() => onPart(p.id)}
              className={cx(
                "inline-flex min-h-[32px] items-center gap-2 rounded-[9px] px-3 text-left text-[13.5px] font-medium",
                part === p.id ? "bg-brand-fill text-brand-ink" : "bg-sunken text-ink-2 hover:text-ink",
              )}
            >
              {p.state && <span aria-hidden className={cx("size-2 rounded-full bg-current", part === p.id ? "" : TONE[p.state.tone], p.state.busy && p.state.tone !== "idle" && "animate-pulse")} />}
              {p.label}
              {p.state && <span className="font-normal">{p.state.text}</span>}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-line px-6 py-3 text-[13.5px] text-ink-2">
          <label className="inline-flex items-center gap-1.5">
            <input type="checkbox" checked={onlyIssues} onChange={(e) => setOnlyIssues(e.target.checked)} /> {t.logOnlyIssues}
          </label>
          <label className="inline-flex items-center gap-1.5">
            <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> {t.logAutoScroll}
          </label>
          <button type="button" onClick={copy} className="ml-auto inline-flex min-h-[32px] items-center gap-1.5 rounded-[9px] border border-edge px-3 font-medium text-ink hover:border-brand hover:text-brand">
            <Copy aria-hidden className="size-3.5" /> {copied ?? t.logCopy}
          </button>
        </div>

        <ol ref={list} role="log" aria-live="polite" aria-label={t.logListAria} className="flex-1 overflow-y-auto py-2 text-[13.5px] leading-[1.5]">
          {lines.length === 0 && <li className="px-6 py-4 text-ink-3">{t.logEmpty}</li>}
          {lines.map((line, index) => (
            <li
              key={`${line.key ?? index}-${line.src}`}
              hidden={!shown(line)}
              className={cx("grid grid-cols-[62px_96px_minmax(0,1fr)] gap-x-3 border-l-[3px] border-transparent py-1 pl-[21px] pr-6 max-sm:grid-cols-[62px_minmax(0,1fr)]", LEVEL_ROW[line.level])}
            >
              <span className="num text-ink-3">{clockTime(new Date(line.t * 1000), lang)}</span>
              <span className="flex min-w-0 items-center gap-1.5 self-start text-ink-2">
                <span aria-hidden className="size-2 shrink-0 rounded-full" style={{ background: sourceColor(line.src) ?? "var(--ink-3)" }} />
                <span className="truncate">{sourceLabel(line.src)}</span>
              </span>
              <span className={cx("min-w-0 break-words max-sm:col-span-2", LEVEL_TEXT[line.level])}>{line.msg}</span>
            </li>
          ))}
        </ol>
      </aside>
    </>
  );
}
