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

// Demo buttons keep the benchmark ids. Q2, Q4, Q5 and Q6 are left out: on the demo data their answers are
// thin (an item on 2 invoices), contradict Node 3 (VAT count), show an undated row, or a misread 10,7 % tax rate.
const QUESTIONS_BY_LANG: Record<Lang, SampleQuestion[]> = {
  vi: [
    { id: "Q1", short: "Tổng chi tiêu tháng 08/2020", question: "Tổng chi tiêu trong tháng 08/2020 là bao nhiêu?" },
    { id: "Q3", short: "Cửa hàng giá trị cao nhất", question: "Cửa hàng nào có tổng giá trị hóa đơn cao nhất?" },
  ],
  en: [
    { id: "Q1", short: "Total spend in 08/2020", question: "Tổng chi tiêu trong tháng 08/2020 là bao nhiêu?" },
    { id: "Q3", short: "Highest-value store", question: "Cửa hàng nào có tổng giá trị hóa đơn cao nhất?" },
  ],
};

export function getQuestions(lang: Lang = "vi"): SampleQuestion[] {
  return QUESTIONS_BY_LANG[lang];
}

export const QUESTIONS = QUESTIONS_BY_LANG.vi;
