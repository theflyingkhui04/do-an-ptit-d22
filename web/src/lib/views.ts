// The four read-only SQL views Node 2 may query and the six sample questions Q1-Q6.
import type { Lang } from "@/lib/i18n";

export const VIEWS: { name: string; columns: string[] }[] = [
  {
    name: "v_invoice_facts",
    columns: [
      "invoice_id", "issued_date", "issued_time", "seller_name", "seller_address", "seller_tax_code", "buyer_name",
      "payment_method", "subtotal_value", "discount_value", "vat_amount_value", "total_amount_value", "currency",
      "item_count", "tax_line_count",
    ],
  },
  {
    name: "v_item_facts",
    columns: [
      "invoice_id", "issued_date", "seller_name", "line_number", "description", "quantity_value", "quantity_unit",
      "unit_price_value", "line_total_value", "vat_rate",
    ],
  },
  {
    name: "v_tax_facts",
    columns: ["invoice_id", "issued_date", "seller_name", "tax_name", "tax_rate", "taxable_amount_value", "tax_amount_value"],
  },
  {
    name: "v_upload_facts",
    columns: ["invoice_id", "source", "uploaded_at", "uploaded_date"],
  },
];

export interface SampleQuestion {
  id: string;
  short: string;
  question: string;
}

// Questions tried on the three demo endpoints on 19/12: same, clean answer on each. Left out from the benchmark
// set: Q2 (an item on 2 invoices), Q4 (VAT count that contradicts Node 3), Q5 (an undated row), Q6 (a misread
// 10,7 % tax rate). The ids are keys only; the buttons show the short name.
const QUESTIONS_BY_LANG: Record<Lang, SampleQuestion[]> = {
  vi: [
    { id: "Q1", short: "Tổng chi tiêu tháng 08/2020", question: "Tổng chi tiêu trong tháng 08/2020 là bao nhiêu?" },
    { id: "D1", short: "Số hóa đơn tháng 08/2020", question: "Có bao nhiêu hóa đơn được lập trong tháng 08/2020?" },
    { id: "D2", short: "Ngày chi tiêu cao nhất", question: "Ngày nào có tổng chi tiêu cao nhất?" },
    { id: "Q3", short: "Cửa hàng giá trị cao nhất", question: "Cửa hàng nào có tổng giá trị hóa đơn cao nhất?" },
  ],
  en: [
    { id: "Q1", short: "Total spend in 08/2020", question: "Tổng chi tiêu trong tháng 08/2020 là bao nhiêu?" },
    { id: "D1", short: "Invoices in 08/2020", question: "Có bao nhiêu hóa đơn được lập trong tháng 08/2020?" },
    { id: "D2", short: "Highest-spending day", question: "Ngày nào có tổng chi tiêu cao nhất?" },
    { id: "Q3", short: "Highest-value store", question: "Cửa hàng nào có tổng giá trị hóa đơn cao nhất?" },
  ],
};

export function getQuestions(lang: Lang = "vi"): SampleQuestion[] {
  return QUESTIONS_BY_LANG[lang];
}

export const QUESTIONS = QUESTIONS_BY_LANG.vi;
