"""[M5-01 web demo] Tasks 5.1 and 5.3: grounded Node 2 prompt, question flow, number check."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.questions import (
    ANSWER_PROMPT,
    ANSWER_PROMPT_VERSION,
    NO_DATA_ANSWER,
    NODE2_PROMPT,
    NODE2_PROMPT_VERSION,
    QuestionService,
    _table_text,
    build_node2_prompt,
    check_demo_sql,
    foreign_words,
    numbers_are_grounded,
    ungrounded_numbers,
)
from tests.api_fakes import HEADERS, FakeCaller, FakeStore, build, endpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
W2_PROMPT = REPO_ROOT / "experiments/configs/w2_v2/system_prompt.md"
W2_PROMPT_SHA256 = "40a0bff9f8a9701e992efeac38f60d48094bc5376649990ba5b22975e413605b"  # frozen w2_v2 prompt, LF bytes
CRLF, LF = bytes([13, 10]), bytes([10])


class QAStore(FakeStore):
    def __init__(self, results: list) -> None:
        super().__init__()
        self.results = list(results)
        self.executed: list[str] = []

    def text_values(self):
        return {"seller_name": ["NHA SACH GD-TC CAM PHA", "THUC COFFEE"]}

    def categorical_values(self):
        return {"extraction_status": ["partial"], "document_type": ["retail_receipt"], "currency": ["VND"],
                "payment_method": [], "tax_name": ["VAT"]}

    def run_readonly(self, sql):
        self.executed.append(sql)
        outcome = self.results.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def scripted(*replies: str) -> FakeCaller:
    queue = list(replies)
    return FakeCaller("static", content=lambda request: queue.pop(0))


class Bound:
    """A QuestionService with its endpoint callers fixed, so tests read like ``qa.answer(question)``."""

    def __init__(self, qa: QuestionService, sql_caller, answer_caller) -> None:
        self.qa, self.sql_caller, self.answer_caller = qa, sql_caller, answer_caller

    def answer(self, question: str) -> dict:
        return self.qa.answer(question, self.sql_caller, answer_caller=self.answer_caller)


def service(store, sql_caller, answer_caller=None) -> Bound:
    # Separate scripted callers for SQL and the short answer keep the two replies apart.
    return Bound(QuestionService(store), sql_caller, answer_caller or scripted("Không dùng."))


# ---------------------------------------------------------------- 5.1 prompt
def test_prompt_lists_the_values_present_in_the_database():
    prompt = build_node2_prompt({"extraction_status": ["partial"], "currency": ["VND"]}, today="2026-11-08")
    assert "- extraction_status: 'partial'" in prompt
    assert "'success'" not in prompt
    assert "v_invoice_facts(invoice_id, run_id," in prompt and "v_tax_facts(" in prompt
    assert "{{" not in prompt


def test_frozen_w2_prompt_is_unchanged():
    build_node2_prompt({"extraction_status": ["partial"]})
    data = W2_PROMPT.read_bytes().replace(CRLF, LF)
    assert hashlib.sha256(data).hexdigest() == W2_PROMPT_SHA256


# ---------------------------------------------------------------- 5.3 flow
def test_answerable_question():
    store = QAStore([(["total"], [[4930094.0]])])
    qa = service(store, scripted("SELECT SUM(total_amount_value) AS total FROM v_invoice_facts "
                                 "WHERE issued_date LIKE '2020-08-%'"),
                 scripted("Tổng tiền các hoá đơn tháng 8 năm 2020 là 4.930.094 đồng."))
    result = qa.answer("Tổng tiền các hoá đơn tháng 8 năm 2020 là bao nhiêu?")
    assert result["status"] == "ok" and result["warning"] is None
    assert result["sql"].startswith("SELECT SUM(total_amount_value)") and result["sql"].endswith("LIMIT 200")
    assert result["rows"] == [[4930094.0]] and result["answer"].endswith("4.930.094 đồng.")
    assert result["repairs"] == 0
    assert [c["step"] for c in result["calls"]] == ["node2", "answer"]
    assert result["prompt_versions"] == {"node2": "node2_text_to_sql_demo.v4", "answer": "node3_answer_demo.v2"}


def test_rejected_sql_is_repaired_once_and_never_executed():
    store = QAStore([(["n"], [[29]])])
    qa = service(store, scripted("SELECT status FROM v_invoice_facts", "SELECT COUNT(*) AS n FROM v_invoice_facts"),
                 scripted("Có 29 hoá đơn."))
    result = qa.answer("Có bao nhiêu hoá đơn?")
    assert result["status"] == "ok" and result["repairs"] == 1
    assert result["first_error"].startswith("UNKNOWN_COLUMN")
    assert store.executed == ["SELECT COUNT(*) AS n FROM v_invoice_facts LIMIT 200"]


def test_database_error_is_repaired_once():
    store = QAStore([RuntimeError("operator does not exist: text > integer"), (["n"], [[3]])])
    qa = service(store, scripted("SELECT COUNT(*) AS n FROM v_invoice_facts WHERE issued_date > 5",
                                 "SELECT COUNT(*) AS n FROM v_invoice_facts WHERE issued_date > '2020-08-05'"),
                 scripted("Có 3 hoá đơn."))
    result = qa.answer("Có bao nhiêu hoá đơn sau ngày 5/8/2020?")
    assert result["status"] == "ok" and result["repairs"] == 1 and len(store.executed) == 2


def test_still_failing_after_repair_is_an_error_without_answer():
    store = QAStore([RuntimeError("syntax error"), RuntimeError("syntax error again")])
    qa = service(store, scripted("SELECT COUNT(*) AS n FROM v_invoice_facts", "SELECT COUNT(*) AS n FROM v_invoice_facts"))
    result = qa.answer("Có bao nhiêu hoá đơn?")
    assert result["status"] == "error" and result["answer"] is None
    assert "syntax error again" in result["error"]


def test_zero_rows_is_no_data_without_calling_the_answer_model():
    answer = scripted()
    store = QAStore([(["seller_name"], [])])
    qa = service(store, scripted("SELECT seller_name FROM v_invoice_facts WHERE issued_date LIKE '2030-%'"), answer)
    result = qa.answer("Hoá đơn năm 2030 của ai?")
    assert result["status"] == "no_data" and result["answer"] == NO_DATA_ANSWER
    assert answer.calls == []


# 14/11: the console compares endpoints, so a flawed answer is shown with its flags, never hidden
def test_an_answer_with_a_number_outside_the_rows_is_shown_and_flagged():
    store = QAStore([(["total"], [[4930094.0]])])
    qa = service(store, scripted("SELECT SUM(total_amount_value) AS total FROM v_invoice_facts"),
                 scripted("Tổng là 4.930.095 đồng."))
    result = qa.answer("Tổng tiền là bao nhiêu?")
    assert result["status"] == "ok" and result["answer"] == "Tổng là 4.930.095 đồng."
    assert result["warning"] == "fabricated_number" and result["ungrounded_numbers"] == ["4.930.095"]
    assert result["foreign_words"] == [] and result["rows"] == [[4930094.0]]
    assert "withheld_answer" not in result


def test_number_grounding_rules():
    rows = [[4930094.0, "2020-08-10", 170003.2413]]
    assert numbers_are_grounded("Tổng 4.930.094 đồng ngày 10/08/2020", rows, "câu hỏi")
    assert numbers_are_grounded("Trung bình 170.003 đồng", rows, "")
    assert numbers_are_grounded("Trung bình 170.003,24 đồng", rows, "")
    assert numbers_are_grounded("Có 1 dòng", rows, "")                    # row count
    assert numbers_are_grounded("Trong tháng 8 năm 2020", [[1]], "tháng 8 năm 2020")  # from the question
    assert not numbers_are_grounded("Tổng 4.930.095 đồng", rows, "")
    assert not numbers_are_grounded("Khoảng 5 triệu", rows, "")


def test_question_endpoint_validation_and_wiring():
    store = QAStore([(["n"], [[29]])])
    queue = ["SELECT COUNT(*) AS n FROM v_invoice_facts", "Có 29 hoá đơn."]
    caller = FakeCaller("flexsds-serve", content=lambda request: queue.pop(0))
    app, _, _ = build(store=store, questions=QuestionService(store), endpoints=[endpoint("ep_0000aaaa", "flexsds-serve")],
                      callers={"ep_0000aaaa": caller})
    with TestClient(app) as client:
        ask = lambda body: client.post("/api/questions", headers=HEADERS, json=body)
        assert ask({"question": "", "endpoint_id": "ep_0000aaaa"}).status_code == 422
        assert ask({"question": "x" * 501, "endpoint_id": "ep_0000aaaa"}).status_code == 422
        assert ask({"question": "Có bao nhiêu hoá đơn?"}).status_code == 422
        assert ask({"question": "Có bao nhiêu hoá đơn?", "endpoint_id": "ep_missing"}).status_code == 422
        assert ask({"question": "Có bao nhiêu hoá đơn?", "endpoint_id": "ep_0000ffff"}).status_code == 404
        body = ask({"question": " Có bao nhiêu hoá đơn? ", "endpoint_id": "ep_0000aaaa"}).json()
    assert body["status"] == "ok" and body["answer"] == "Có 29 hoá đơn."
    assert body["question"] == "Có bao nhiêu hoá đơn?" and body["endpoint"] == {"endpoint_id": "ep_0000aaaa", "name": "flexsds-serve"}
    assert [c["endpoint"] for c in body["calls"]] == ["flexsds-serve", "flexsds-serve"]


def test_query_only_runs_the_sql_for_node3():
    store = QAStore([(["n"], [[3]]), (["x"], [])])
    qa = QuestionService(store)
    caller = scripted("SELECT COUNT(*) AS n FROM v_invoice_facts", "SELECT 1 AS x FROM v_invoice_facts WHERE 1 = 0")
    first = qa.query("Có bao nhiêu hoá đơn?", caller)
    assert first["status"] == "ok" and first["rows"] == [[3]] and first["answer"] is None
    assert [c["step"] for c in first["calls"]] == ["node2"]
    assert qa.query("Rỗng?", caller)["status"] == "no_data"


def test_prompt_explains_uploads_and_today_in_vietnam():
    prompt = build_node2_prompt({"source": ["devset", "upload"]}, today="2026-11-08")
    assert "v_upload_facts(invoice_id, source, uploaded_at, uploaded_date)" in prompt
    assert "2026-11-08" in prompt and "- source: 'devset', 'upload'" in prompt
    assert "uploaded_date" in prompt and "issued_date" in prompt


def test_vietnam_today_uses_utc_plus_seven():
    from datetime import datetime, timezone

    from src.api.questions import vietnam_today

    assert vietnam_today(datetime(2026, 11, 8, 17, 30, tzinfo=timezone.utc)) == "2026-11-09"
    assert vietnam_today(datetime(2026, 11, 8, 16, 59, tzinfo=timezone.utc)) == "2026-11-08"


def test_a_clean_answer_carries_empty_flags():
    store = QAStore([(["total"], [[4930094.0]])])
    qa = service(store, scripted("SELECT SUM(total_amount_value) AS total FROM v_invoice_facts"),
                 scripted("Tổng là 4.930.094 đồng."))
    result = qa.answer("Tổng tiền là bao nhiêu?")
    assert result["answer"] == "Tổng là 4.930.094 đồng." and result["warning"] is None
    assert result["foreign_words"] == [] and result["ungrounded_numbers"] == []


def test_all_null_result_is_no_data_without_the_answer_model():
    answer = scripted()
    store = QAStore([(["buyer_tax_code"], [[None]])])
    qa = service(store, scripted("SELECT DISTINCT buyer_tax_code FROM v_invoice_facts"), answer)
    result = qa.answer("Mã số thuế của người mua là gì?")
    assert result["status"] == "no_data" and result["answer"] == NO_DATA_ANSWER
    assert answer.calls == []


def test_zero_is_a_value_not_missing_data():
    store = QAStore([(["n"], [[0]])])
    qa = service(store, scripted("SELECT COUNT(*) AS n FROM v_invoice_facts WHERE issued_date LIKE '2030-%'"),
                 scripted("Có 0 hoá đơn."))
    assert qa.answer("Năm 2030 có bao nhiêu hoá đơn?")["answer"] == "Có 0 hoá đơn."


def test_question_is_sent_as_typed_and_prompt_says_data_has_no_marks():
    sql_caller = scripted("SELECT COUNT(*) AS n FROM v_invoice_facts")
    store = QAStore([(["n"], [[29]])])
    qa = service(store, sql_caller, scripted("Có 29 hoá đơn."))
    qa.answer("Có bao nhiêu hoá đơn Sữa tươi?")
    messages = sql_caller.calls[0]["messages"]
    assert messages[1]["content"] == "Có bao nhiêu hoá đơn Sữa tươi?"
    assert "no Vietnamese marks" in messages[0]["content"]


def test_accented_names_in_the_sql_are_matched_against_the_unaccented_data():
    store = QAStore([(["t"], [[75000.0]])])
    qa = service(store, scripted("SELECT SUM(total_amount_value) AS t FROM v_invoice_facts "
                                 "WHERE seller_name ILIKE '%Nhà sách Cẩm Phả%'"),
                 scripted("Tổng là 75.000 đồng."))
    result = qa.answer("Tổng tiền các hoá đơn của Nhà sách Cẩm Phả là bao nhiêu?")
    assert "ILIKE '%nha%sach%cam%pha%'" in store.executed[0]
    assert result["sql"] == store.executed[0] and result["status"] == "ok"
    assert result["text_rewrites"] == [{"column": "seller_name", "from": "%Nhà sách Cẩm Phả%",
                                        "to": "%nha%sach%cam%pha%"}]


def test_a_union_is_repaired_into_one_select():
    store = QAStore([(["n"], [[12]])])
    sql_caller = scripted(
        "SELECT COUNT(*) AS n FROM v_invoice_facts WHERE issued_date LIKE '2020-08-10%' UNION "
        "SELECT COUNT(*) AS n FROM v_invoice_facts WHERE issued_date LIKE '2020-08-11%'",
        "SELECT COUNT(*) AS n FROM v_invoice_facts WHERE issued_date BETWEEN '2020-08-10' AND '2020-08-12'")
    result = service(store, sql_caller, scripted("Có 12 hoá đơn.")).answer("Từ ngày 10 đến 12/8/2020 có bao nhiêu hoá đơn?")
    assert result["repairs"] == 1 and result["first_error"].startswith("COMPOUND_SELECT")
    assert result["rows"] == [[12]] and len(store.executed) == 1


# ---------------------------------------------------------------- 14/11: a Turkish word in a live answer ("beğen")
def test_foreign_words_are_found_but_vietnamese_names_and_units_pass():
    assert foreign_words("Tổng tiền là 75.000. beğen dữ liệu không đủ") == ["beğen"]
    assert foreign_words("Tra loi: City of Angels指的是哪个城市？") == ["Angels指的是哪个城市"]
    assert foreign_words("Cửa hàng THUC COFFEE, Banh OREO 137g, Saigon Co.op: 75.000 đ (10%) — 2020-08-16") == []
    assert foreign_words("Đường Trần Phú, Quảng Ngãi, ỨNG DỤNG, Ỹ, ữ") == []


def test_an_answer_with_foreign_words_is_shown_and_flagged():
    store = QAStore([(["t"], [[75000.0]])])
    qa = service(store, scripted("SELECT SUM(total_amount_value) AS t FROM v_invoice_facts"),
                 scripted("Tổng tiền là 75.000. beğen dữ liệu không đủ."))
    result = qa.answer("Tổng tiền là bao nhiêu?")
    assert result["status"] == "ok" and result["answer"] == "Tổng tiền là 75.000. beğen dữ liệu không đủ."
    assert result["warning"] == "foreign_text" and result["foreign_words"] == ["beğen"]
    assert result["ungrounded_numbers"] == []


def test_both_flags_are_kept_when_an_answer_has_both_problems():
    store = QAStore([(["t"], [[75000.0]])])
    qa = service(store, scripted("SELECT SUM(total_amount_value) AS t FROM v_invoice_facts"),
                 scripted("Tổng tiền là 76.000. beğen"))
    result = qa.answer("Tổng tiền là bao nhiêu?")
    assert result["answer"] == "Tổng tiền là 76.000. beğen"
    assert result["foreign_words"] == ["beğen"] and result["ungrounded_numbers"] == ["76.000"]


# ---------------------------------------------------------------- 14/11: "75000.0" in the answer table
def test_answer_table_writes_whole_floats_without_the_trailing_zero():
    """Replayed on vanilla (no speculative decoding): with "75000.0" in the table, Qwen2.5-7B-AWQ wrote
    "75.000. beğen" (greedy, 3/3); with "75000" it ended the sentence cleanly."""
    assert _table_text(["t", "avg", "name", "n"], [[75000.0, 170003.24, "MINIMART", None], [541500.0, 0.5, "x", 3]]) == (
        "t | avg | name | n\n75000 | 170003.24 | MINIMART | không có\n541500 | 0.5 | x | 3")


def test_the_answer_prompt_gets_whole_numbers():
    store = QAStore([(["t"], [[75000.0]])])
    answer = scripted("Tổng tiền là 75.000.")
    qa = service(store, scripted("SELECT SUM(total_amount_value) AS t FROM v_invoice_facts"), answer)
    qa.answer("Tổng tiền là bao nhiêu?")
    user = answer.calls[0]["messages"][-1]["content"]
    assert "75000\n" in user + "\n" and "75000.0" not in user


# ---------------------------------------------------------------- 03/12 web demo audit on the prod stack
def test_top_orderings_put_rows_without_a_value_last():
    """Q2 "Mặt hàng nào được mua nhiều nhất?": PostgreSQL sorts NULL first in DESC, so an item whose receipts
    print no quantity (SUM = NULL) came out as the most bought one."""
    sql = check_demo_sql("SELECT description, SUM(quantity_value) AS tong_so_luong FROM v_item_facts "
                         "GROUP BY description ORDER BY tong_so_luong DESC LIMIT 1")
    assert "ORDER BY tong_so_luong DESC NULLS LAST" in sql
    assert "NULLS" not in check_demo_sql("SELECT issued_date FROM v_invoice_facts ORDER BY issued_date")


def test_empty_cells_reach_the_answer_model_as_khong_co():
    assert _table_text(["description", "tong_so_luong"], [["Sua kun cam dau", None]]) == (
        "description | tong_so_luong\nSua kun cam dau | không có")


def test_answer_prompt_v2_has_no_figure_to_copy_and_explains_empty_cells():
    """v1 showed "ví dụ 4930094 ghi là 4.930.094"; with an empty cell the model answered 4.930.094 (Q2, both lanes)."""
    text = ANSWER_PROMPT.read_text(encoding="utf-8")
    assert ANSWER_PROMPT_VERSION == "node3_answer_demo.v2" and ANSWER_PROMPT_VERSION in text
    assert not re.search(r"\d{4,}", text)
    assert "không có" in text


def test_node2_prompt_v4_names_the_columns_for_spending_and_tax_words():
    """Q1 summed subtotal_value for "chi tiêu"; Q6 used a column vat_rate that the views do not have."""
    text = NODE2_PROMPT.read_text(encoding="utf-8")
    assert NODE2_PROMPT_VERSION == "node2_text_to_sql_demo.v4" and NODE2_PROMPT_VERSION in text
    lines = text.splitlines()
    assert any("chi tiêu" in line and "total_amount_value" in line for line in lines)
    assert any("thuế suất" in line and "tax_rate" in line for line in lines)
    assert any("loại thuế" in line and "tax_name" in line for line in lines)


def test_remaining_rows_and_list_ordinals_are_not_unverified_numbers():
    rows = [[f"2020-09-{day}", 1000.0 * day] for day in range(11, 21)]
    answer = "Năm ngày đầu: 11.000, 12.000, 13.000, 14.000 và 15.000. Còn lại 5 dòng nữa."
    assert ungrounded_numbers(answer, rows, "Tổng tiền theo từng ngày?", listing=True) == []
    # 03/12 live Q5: the model listed 9 of 10 rows, not 5, and said one row was left
    nine = "Chín ngày: 11.000, 12.000, 13.000, 14.000, 15.000, 16.000, 17.000, 18.000, 19.000. Còn lại 1 dòng nữa."
    assert ungrounded_numbers(nine, rows, "Tổng tiền theo từng ngày?", listing=True) == []
    # a report (no listing rule) still flags a small invented number
    assert ungrounded_numbers("Tổng 11.000, tăng 7%.", rows, "báo cáo") == ["7"]
    listed = "Danh sách:\n1. A: 1.000\n9. B: 9.000\n10. C: 10.000"
    assert ungrounded_numbers(listed, [["A", 1000.0], ["B", 9000.0], ["C", 10000.0]], "câu hỏi") == []
    assert ungrounded_numbers("Tổng số lượng là 4.930.094.", [["Sua kun cam dau", None]], "câu hỏi") == ["4.930.094"]
