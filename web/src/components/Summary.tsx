"use client";

import { Check, CircleAlert } from "lucide-react";
import type { ReactNode } from "react";

import { Dot, H2, PANEL, cx } from "@/components/ui";
import { formatMs, formatSpeedup } from "@/lib/format";
import { useI18n } from "@/lib/i18n";

// The closing comparison of a node, the same on the three pages: one row per endpoint, a mark per check, TPOT as bars.

export interface SpeedSide {
  name: string;
  color: string;
  tpotMs: number | null | undefined;
}

export interface SummaryRow {
  id: string;
  name: string;
  color: string;
  cells: ReactNode[];
}

// wrap: for a sentence; a short mark stays on one line
export function Verdict({ ok, wrap = false, children }: { ok: boolean; wrap?: boolean; children: ReactNode }) {
  const Icon = ok ? Check : CircleAlert;
  return (
    <span className={cx("inline-flex min-h-[30px] max-w-full items-center gap-1.5 rounded-[8px] px-2.5 py-1 text-[14px] font-medium", !wrap && "whitespace-nowrap", ok ? "bg-good-tint text-good" : "bg-warn-tint text-warn")}>
      <Icon aria-hidden className="size-4 shrink-0" strokeWidth={2.4} />
      <span data-ok={ok} className="min-w-0 [overflow-wrap:break-word]">{children}</span>
    </span>
  );
}

export function Speed({ mine, base }: { mine: SpeedSide; base: SpeedSide }) {
  const { lang, t } = useI18n();
  if (!mine.tpotMs || !base.tpotMs) return <span className="text-ink-3">{t.insufficientMetrics}</span>;
  const ratio = base.tpotMs / mine.tpotMs;
  const longest = Math.max(mine.tpotMs, base.tpotMs);
  const sides = [mine, base].map((side) => ({ ...side, ms: side.tpotMs as number, text: formatMs(side.tpotMs, lang) }));
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
      <b className={cx("min-w-[8.5em] whitespace-nowrap text-[18px]", ratio >= 1 ? "text-good" : "text-bad")}>
        {ratio >= 1 ? t.fasterBy(formatSpeedup(ratio, lang)) : t.slowerBy(formatSpeedup(1 / ratio, lang))}
      </b>
      <div role="img" aria-label={`TPOT: ${sides.map((s) => `${s.name} ${s.text}`).join(", ")}`} className="grid min-w-[160px] max-w-[320px] flex-1 gap-1.5">
        {sides.map((s) => (
          <span key={s.name} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-2.5">
            <i className="block h-2 overflow-hidden rounded-[3px] bg-sunken">
              <i className="block h-full rounded-[3px]" style={{ width: `${(s.ms / longest) * 100}%`, background: s.color }} />
            </i>
            <span className="num min-w-[54px] whitespace-nowrap text-[13px] text-ink-2">{s.text}</span>
          </span>
        ))}
      </div>
    </div>
  );
}

export function Summary({ refName, columns, rows, footer }: {
  refName: string | null;
  columns: string[];
  rows: SummaryRow[];
  footer?: ReactNode;
}) {
  const { t } = useI18n();
  const compared = refName !== null && rows.length > 0;
  const title = t.compareTableTitle(refName ?? "");
  const heads = [t.colEndpoint, ...columns];
  return (
    <div className={cx(PANEL, "grid gap-1 pb-2", compared ? "pt-4" : "pt-1")}>
      {compared && <h3 className={cx(H2, "px-5")}>{title}</h3>}
      {/* rows stack by the room there is, not by the screen: the rail and the panels take part of it */}
      <div className="@container overflow-x-auto">
        {compared && (
          <table role="table" aria-label={title} className="w-full text-left text-[14px] @max-[740px]:block">
            <thead className="text-[13px] text-ink-2 @max-[740px]:hidden">
              <tr>{heads.map((h) => <th key={h} className="px-5 py-1.5 font-medium">{h}</th>)}</tr>
            </thead>
            <tbody className="@max-[740px]:block">
              {rows.map((row) => (
                <tr key={row.id} role="row" className="border-t border-line @max-[740px]:block @max-[740px]:py-2 @max-[740px]:first:border-t-0">
                  {[<span key="name" className="flex items-center gap-2 font-bold"><Dot color={row.color} />{row.name}</span>, ...row.cells].map((cell, i) => (
                    <td
                      key={heads[i]}
                      role="cell"
                      data-label={heads[i]}
                      className={cx("px-5 py-3.5 align-middle [overflow-wrap:break-word] @max-[740px]:block @max-[740px]:py-1.5",
                        i > 0 && "@max-[740px]:before:mb-1 @max-[740px]:before:block @max-[740px]:before:text-[13px] @max-[740px]:before:text-ink-2 @max-[740px]:before:content-[attr(data-label)]")}
                    >
                      {cell}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {footer && <div className={cx("flex flex-wrap gap-2 px-5 pb-2 pt-3", compared && "border-t border-line")}>{footer}</div>}
      </div>
    </div>
  );
}
