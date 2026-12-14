"use client";

import type { ReactNode } from "react";

import type { InvoicePayload } from "@/lib/api";
import { formatMoney, formatNumber } from "@/lib/format";
import { useI18n } from "@/lib/i18n";

// A saved invoice, laid out the way a till receipt is read: the shop on top, what was bought, then the sums.
export default function InvoiceDetail({ invoice }: { invoice: InvoicePayload }) {
  const { lang, t } = useI18n();
  const part = (name: keyof InvoicePayload) => invoice[name] as Record<string, string | null> | undefined;
  const field = (section: keyof InvoicePayload, key: string) => part(section)?.[key] ?? null;
  const facts: [string, string | null][] = [
    [t.invNumber, field("invoice", "invoice_number")],
    [t.invDate, field("invoice", "issued_date")],
    [t.invTime, field("invoice", "issued_time")],
    [t.invPayment, field("invoice", "payment_method")],
    [t.invBuyer, field("buyer", "name")],
    [t.invPhone, field("seller", "phone")],
    [t.invTaxCode, field("seller", "tax_code")],
  ];
  const totals: [string, string][] = [
    ["subtotal", t.invSubtotal],
    ["discount", t.invDiscount],
    ["vat_amount", t.invVat],
    ["total_amount", t.invTotal],
  ];
  const line = (label: string, value: ReactNode, strong = false) => (
    <div key={label} className={strong ? "flex items-baseline justify-between gap-4 pt-1 text-[18px] font-bold" : "flex items-baseline justify-between gap-4"}>
      <dt className={strong ? "" : "shrink-0 text-ink-2"}>{label}</dt>
      <dd className="num m-0 min-w-0 text-right [overflow-wrap:anywhere]">{value}</dd>
    </div>
  );
  return (
    <div className="grid gap-4 text-[14.5px]" aria-label={t.invoiceDataAria}>
      <div className="grid justify-items-center gap-0.5 text-center">
        <b className="text-[20px] leading-tight">
          <span className="sr-only">{t.invSeller} </span>
          {field("seller", "name") ?? "—"}
        </b>
        <span className="text-ink-2">
          <span className="sr-only">{t.invAddress} </span>
          {field("seller", "address") ?? "—"}
        </span>
      </div>
      <dl className="perforation m-0 grid gap-1 pt-3.5">{facts.map(([label, value]) => line(label, value ?? "—"))}</dl>

      <div className="perforation grid gap-1.5 pt-3.5">
        <h3 className="font-semibold">{t.invItemsTitle(invoice.items.length)}</h3>
        {invoice.items.length === 0 ? (
          <p className="text-ink-3">{t.invNoItems}</p>
        ) : (
          <table className="w-full text-left text-[14px]" aria-label={t.invItemsTableAria}>
            <thead className="text-[13px] text-ink-2">
              <tr>
                <th className="w-6 py-1 pr-2 font-medium">#</th>
                <th className="py-1 pr-2 font-medium">{t.invItemCol}</th>
                <th className="py-1 pr-2 text-right font-medium">{t.invQtyCol}</th>
                <th className="py-1 pr-2 text-right font-medium">{t.invUnitPriceCol}</th>
                <th className="py-1 text-right font-medium">{t.invLineTotalCol}</th>
              </tr>
            </thead>
            <tbody className="num">
              {invoice.items.map((item, index) => (
                <tr key={`${item.line_number}-${index}`} className="align-top">
                  <td className="py-1 pr-2 text-ink-3">{item.line_number}</td>
                  <td className="py-1 pr-2 [overflow-wrap:anywhere]">{item.description ?? "—"}</td>
                  <td className="py-1 pr-2 text-right">{formatNumber(item.quantity?.value, lang)}</td>
                  <td className="py-1 pr-2 text-right">{formatNumber(item.unit_price?.value, lang)}</td>
                  <td className="py-1 text-right font-medium">{formatNumber(item.line_total?.value, lang)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <dl className="perforation m-0 grid gap-1 pt-3.5">
        {totals.map(([key, label]) => line(label, formatMoney(invoice.totals[key]?.value, invoice.totals[key]?.currency, lang), key === "total_amount"))}
      </dl>

      {invoice.taxes.length > 0 && (
        <div className="perforation grid gap-1 pt-3.5">
          <h3 className="font-semibold">{t.invTaxesTitle(invoice.taxes.length)}</h3>
          <dl className="m-0 grid gap-1">
            {invoice.taxes.map((tax, index) => (
              <div key={index} className="flex items-baseline justify-between gap-4">
                <dt className="text-ink-2">{tax.tax_name ?? t.invTaxDefault} {tax.tax_rate !== null ? `${formatNumber(tax.tax_rate, lang)}%` : ""}</dt>
                <dd className="num m-0">{formatMoney(tax.tax_amount?.value, tax.tax_amount?.currency, lang)}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}
    </div>
  );
}
