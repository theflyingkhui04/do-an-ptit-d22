"use client";

import { useEffect, useRef, useState } from "react";

import { formatNumber, formatShortMoney } from "@/lib/format";
import { useI18n } from "@/lib/i18n";

export interface Series {
  name: string;
  color: string;
  values: (number | null)[];
  dashed?: boolean;
}

function ticksFor(lo: number, hi: number): number[] {
  const raw = (hi - lo) / 4 || Math.abs(hi) / 4 || 1;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((k) => k * mag).find((v) => v >= raw) ?? raw;
  const ticks: number[] = [];
  for (let t = Math.floor(lo / step) * step; t <= Math.ceil(hi / step) * step + step / 2; t += step) ticks.push(Number(t.toPrecision(6)));
  return ticks;
}

/** The width of the element, so a chart fills its panel and its letters keep their size. */
function useWidth(start: number, least: number) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(start);
  useEffect(() => {
    if (!ref.current || typeof ResizeObserver === "undefined") return;
    const watch = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width > 0) setWidth(Math.max(least, Math.round(entry.contentRect.width)));
    });
    watch.observe(ref.current);
    return () => watch.disconnect();
  }, [least]);
  return [ref, width] as const;
}

export function LineChart({ label, loads, series, format, reference, referenceLabel }: {
  label: string;
  loads: number[];
  series: Series[];
  format: (value: number) => string;
  reference?: number;
  referenceLabel?: string;
}) {
  const { t } = useI18n();
  const [box, W] = useWidth(880, 520);
  const all = series.flatMap((s) => s.values.filter((v): v is number => v !== null)).concat(reference === undefined ? [] : [reference]);
  const ticks = ticksFor(Math.min(...all), Math.max(...all));
  const nameOf = (s: Series) => (s.name.length > 22 ? `${s.name.slice(0, 21)}…` : s.name);
  const widest = Math.max(0, ...series.map((s) => nameOf(s).length + 9)); // the name, a space and its value
  const H = 312, L = 70, R = Math.min(230, 20 + widest * 7.8), T = 18, B = 52;
  const lo = ticks[0], hi = ticks[ticks.length - 1];
  const x = (i: number) => (loads.length === 1 ? (L + W - R) / 2 : L + (i * (W - L - R)) / (loads.length - 1));
  const y = (v: number) => T + ((hi - v) * (H - T - B)) / (hi - lo || 1);
  const ends = series
    .map((s) => ({ s, last: [...s.values].reverse().find((v) => v !== null) ?? null }))
    .filter((e): e is { s: Series; last: number } => e.last !== null)
    .sort((a, b) => b.last - a.last);
  const labelY: number[] = [];
  for (const e of ends) labelY.push(Math.max(y(e.last) + 5, (labelY[labelY.length - 1] ?? -Infinity) + 18));
  return (
    <div ref={box}>
      <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full min-w-[520px]" role="img" aria-label={label}>
        {ticks.map((tick) => (
          <g key={tick}>
            <line x1={L} x2={W - R} y1={y(tick)} y2={y(tick)} stroke="var(--line)" />
            <text x={L - 10} y={y(tick) + 5} textAnchor="end" fontSize={14} fill="var(--ink-3)">{format(tick)}</text>
          </g>
        ))}
        {reference !== undefined && (
          <>
            <line x1={L} x2={W - R} y1={y(reference)} y2={y(reference)} stroke="var(--ink)" strokeWidth={2} />
            {referenceLabel && <text x={L + 8} y={y(reference) - 8} fontSize={14} fill="var(--ink-2)">{referenceLabel}</text>}
          </>
        )}
        {loads.map((c, i) => (
          <text key={c} x={x(i)} y={H - B + 22} textAnchor="middle" fontSize={14} fill="var(--ink-3)">{c}</text>
        ))}
        <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle" fontSize={13} fill="var(--ink-3)">{t.concurrencyAxis}</text>
        {series.map((s) => {
          const points = s.values.map((v, i) => (v === null ? null : `${x(i)},${y(v)}`)).filter(Boolean).join(" ");
          return (
            <g key={s.name}>
              <polyline points={points} fill="none" stroke={s.color} strokeWidth={2.5} strokeLinejoin="round" strokeDasharray={s.dashed ? "6 5" : undefined} />
              {s.values.map((v, i) => v !== null && (
                <circle key={i} cx={x(i)} cy={y(v)} r={5} fill={s.color} stroke="var(--surface)" strokeWidth={2}>
                  <title>{`${s.name}, Concurrency ${loads[i]}: ${format(v)}`}</title>
                </circle>
              ))}
            </g>
          );
        })}
        {ends.map((e, i) => (
          <text key={e.s.name} x={W - R + 14} y={labelY[i]} fontSize={14} fontWeight={600} fill="var(--ink)">
            {`${nameOf(e.s)} ${format(e.last)}`}
          </text>
        ))}
      </svg>
    </div>
  );
}

export function BarChart({ rows, horizontal, color = "var(--brand-fill)", unit = "VND", label }: {
  rows: [string, number][];
  horizontal?: boolean;
  color?: string;
  unit?: string;
  label: string;
}) {
  const { lang } = useI18n();
  const max = Math.max(1, ...rows.map((r) => r[1]));
  const fmt = (v: number) => `${formatNumber(v, lang)}${unit ? ` ${unit}` : ""}`;
  // names are never cut: rows when asked for, or when they cannot fit under their columns
  if (horizontal || !namesFitUnderColumns(rows.map(([k]) => k))) {
    return <div role="img" aria-label={label}><BarRows rows={rows} max={max} color={color} fmt={fmt} /></div>;
  }
  const short = (v: number) => (!unit ? formatNumber(v, lang) : formatShortMoney(v, lang));
  const peak = rows.reduce((best, r, i) => (r[1] > rows[best][1] ? i : best), 0);
  const crowded = rows.length > 8;
  return (
    <div role="img" aria-label={label}>
      <div className="hidden h-[236px] items-end gap-1.5 pt-1 sm:flex sm:gap-2.5">
        {rows.map(([k, v], i) => (
          <div key={`${k}-${i}`} className="relative flex h-full min-w-0 flex-1 flex-col items-center justify-end gap-1 pb-10 after:absolute after:inset-x-0 after:bottom-[39px] after:border-b after:border-edge">
            {(!crowded || i === peak) && <span className="num whitespace-nowrap text-[13px] font-semibold">{short(v)}</span>}
            <span
              className="w-[72%] max-w-12 rounded-t-[4px]"
              style={{ height: `calc((100% - 20px) * ${Math.max(0.01, v / max)})`, background: color }}
              title={`${k}: ${fmt(v)}`}
            />
            <span className="absolute bottom-0 line-clamp-2 h-[34px] max-w-full text-center text-[12.5px] leading-tight text-ink-2">{k}</span>
          </div>
        ))}
      </div>
      <div className="sm:hidden"><BarRows rows={rows} max={max} color={color} fmt={fmt} /></div>
    </div>
  );
}

/** Name, bar and value per row: one line on wide screens (the name may wrap), the name on its own line on phones. */
function BarRows({ rows, max, color, fmt }: { rows: [string, number][]; max: number; color: string; fmt: (v: number) => string }) {
  return (
    <div className="grid gap-2.5">
      {rows.map(([k, v], i) => (
        <div key={`${k}-${i}`} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-0.5 text-[13.5px] sm:grid-cols-[minmax(0,14em)_minmax(0,1fr)_auto]">
          <span className="col-span-2 text-ink-2 sm:col-span-1 sm:text-right" title={k}>{k}</span>
          <span className="h-4">
            <span className="block h-full rounded-r-[4px]" style={{ width: `${Math.max(1, (v / max) * 100)}%`, background: color }} title={`${k}: ${fmt(v)}`} />
          </span>
          <span className="num whitespace-nowrap font-semibold">{fmt(v)}</span>
        </div>
      ))}
    </div>
  );
}

/** Two lines of ~6.6px letters under each column of a ~440px card; a word may break at a space or a hyphen. */
function namesFitUnderColumns(names: string[]): boolean {
  const chars = Math.floor((440 / Math.max(1, names.length) - 10) / 6.6);
  return names.every((name) => name.length <= chars * 2 && name.split(/[\s-]+/).every((word) => word.length <= chars));
}
