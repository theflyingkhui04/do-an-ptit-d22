import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import Console from "@/components/Console";
import { ApiError, createApi, type Api, type BenchRun, type DetectResult, type Endpoint, type Job, type QuestionResult, type ReportData, type ReportResult, type SpeedResult } from "@/lib/api";
import { leafFields } from "@/lib/fields";

import { BASE, ENDPOINTS, FAST, INVOICE, REPORT, doneJob, endpoint, fakeApi, jobEvents, jpegFile, question, run, speedRun } from "./fakes";

function open(page: string, api: Api) {
  window.sessionStorage.setItem("ptit-demo-key", "good-key-123");
  window.history.replaceState(null, "", page ? `#${page}` : "/");
  render(<Console makeApi={() => api} pollMs={0} />);
}

describe("demo key gate and language switcher", () => {
  it("shows an error for a wrong key and opens the console for a good one", async () => {
    window.history.replaceState(null, "", "/");
    const endpoints = vi.fn(async () => {
      throw new ApiError(401, "Invalid key");
    });
    const user = userEvent.setup();
    const { unmount } = render(<Console makeApi={() => fakeApi({ endpoints })} />);
    await user.type(await screen.findByLabelText("Mật khẩu truy cập"), "wrong-key");
    await user.click(screen.getByRole("button", { name: "Đăng nhập" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Mật khẩu không đúng.");
    unmount();

    render(<Console makeApi={() => fakeApi()} />);
    await user.type(await screen.findByLabelText("Mật khẩu truy cập"), "good-key-123");
    await user.click(screen.getByRole("button", { name: "Đăng nhập" }));
    expect(await screen.findByRole("heading", { level: 1, name: "Trích xuất hóa đơn" })).toBeInTheDocument();
    expect(window.sessionStorage.getItem("ptit-demo-key")).toBe("good-key-123");
  });

  it("opens straight on the console with a preset key and hides sign out", async () => {
    window.sessionStorage.clear();
    window.history.replaceState(null, "", "/");
    let sent: (() => string | null) | null = null;
    render(<Console makeApi={(getKey) => { sent = getKey; return fakeApi(); }} presetKey="preset-key-1" />);
    expect(await screen.findByRole("heading", { level: 1, name: "Trích xuất hóa đơn" })).toBeInTheDocument();
    expect(screen.queryByLabelText("Mật khẩu truy cập")).toBeNull();
    expect(sent!()).toBe("preset-key-1");
    expect(screen.queryByRole("button", { name: "Đăng xuất" })).toBeNull();
  });

  it("falls back to the key prompt when the preset key is refused", async () => {
    window.sessionStorage.clear();
    window.history.replaceState(null, "", "/");
    const endpoints = vi.fn(async () => {
      throw new ApiError(401, "Unauthorized");
    });
    render(<Console makeApi={() => fakeApi({ endpoints })} presetKey="old-key" />);
    expect(await screen.findByLabelText("Mật khẩu truy cập")).toBeInTheDocument();
  });

  it("switches between Vietnamese and English via the header toggle and persists the choice", async () => {
    open("result", fakeApi());
    const user = userEvent.setup();
    expect(await screen.findByRole("heading", { level: 1, name: "Đo hiệu năng" })).toBeInTheDocument();
    const switcher = screen.getByRole("group", { name: "Ngôn ngữ giao diện" });
    await user.click(within(switcher).getByRole("button", { name: "en" }));
    expect(screen.getByRole("heading", { level: 1, name: "Benchmark" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add endpoint" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Run benchmark" })).toBeInTheDocument();
    expect(window.localStorage.getItem("flexsds-lang")).toBe("en");
    expect(document.documentElement.lang).toBe("en");

    await user.click(screen.getByRole("button", { name: "vi" }));
    expect(screen.getByRole("heading", { level: 1, name: "Đo hiệu năng" })).toBeInTheDocument();
    expect(window.localStorage.getItem("flexsds-lang")).toBe("vi");
  });
});

describe("brand", () => {
  const logo = (variant: "light" | "dark") => document.querySelector(`img[src*="flexsds-icon-${variant}"]`);

  it("uses the white tile on the key card and sidebar", async () => {
    window.sessionStorage.clear();
    window.history.replaceState(null, "", "/");
    const { unmount } = render(<Console makeApi={() => fakeApi()} />);
    await screen.findByLabelText("Mật khẩu truy cập");
    expect(logo("light")).toHaveAttribute("alt", "");
    expect(logo("light")).toHaveClass("ring-1");
    unmount();

    open("", fakeApi());
    await screen.findByRole("navigation", { name: "Điều hướng" });
    expect(logo("light")).toHaveAttribute("alt", "");
    expect(logo("dark")).toBeNull();
  });

  it("ships small icons", () => {
    for (const file of ["public/brand/flexsds-icon-light.png",
      "src/app/icon.png", "src/app/apple-icon.png", "src/app/favicon.ico"]) {
      expect(statSync(join(process.cwd(), file)).size).toBeLessThan(20_000);
    }
  });
});

describe("work keeps running on other pages", () => {
  const navLink = (name: RegExp) =>
    within(screen.getByRole("navigation", { name: "Điều hướng" })).getByRole("link", { name });

  it("finishes a Node 2 question while another page is open", async () => {
    const pending: ((result: QuestionResult) => void)[] = [];
    const api = fakeApi({ ask: vi.fn(() => new Promise<QuestionResult>((resolve) => pending.push(resolve))) });
    open("node2", api);
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: /^Tổng chi tiêu tháng 08\/2020/ }));
    await waitFor(() => expect(pending.length).toBeGreaterThan(0));

    await user.click(navLink(/Trích xuất hóa đơn/));
    act(() => pending.forEach((resolve) => resolve(question())));
    await user.click(navLink(/Truy vấn SQL/));
    expect((await screen.findAllByText(question().answer!))[0]).toBeVisible();
  });

  it("marks a page that is running, then one whose new result is not seen yet", async () => {
    const pending: ((result: QuestionResult) => void)[] = [];
    open("node2", fakeApi({ ask: vi.fn(() => new Promise<QuestionResult>((resolve) => pending.push(resolve))) }));
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: /^Tổng chi tiêu tháng 08\/2020/ }));
    await waitFor(() => expect(pending.length).toBeGreaterThan(0));

    await user.click(navLink(/Trích xuất hóa đơn/));
    expect(navLink(/Truy vấn SQL/)).toHaveAccessibleName(/đang chạy/);
    act(() => pending.forEach((resolve) => resolve(question())));
    await waitFor(() => expect(navLink(/Truy vấn SQL/)).toHaveAccessibleName(/có kết quả mới/));
    await user.click(navLink(/Truy vấn SQL/));
    expect(navLink(/Truy vấn SQL/)).not.toHaveAccessibleName(/có kết quả mới|đang chạy/);
  });

  it("keeps following a Node 1 job while another page is open", async () => {
    const queued: Job = { ...doneJob(), status: "node1", invoice_id: null, result: {} };
    let release!: () => void;
    const gate = new Promise<void>((resolve) => (release = resolve));
    const job = vi.fn().mockResolvedValueOnce(queued).mockImplementation(async () => {
      await gate;
      return doneJob();
    });
    open("node1", fakeApi({ job }));
    const user = userEvent.setup();
    await user.upload(await screen.findByLabelText("Ảnh hóa đơn"), jpegFile());
    await user.click(screen.getByRole("button", { name: "Bắt đầu" }));
    await waitFor(() => expect(job.mock.calls.length).toBeGreaterThanOrEqual(2));

    await user.click(navLink(/Truy vấn SQL/));
    act(() => release());
    await user.click(navLink(/Trích xuất hóa đơn/));
    expect(await screen.findByRole("table", { name: "So sánh với vanilla" })).toBeVisible();
  });
});

describe("node 2 samples", () => {
  it("asks about the highest-value store", async () => {
    const api = fakeApi();
    open("node2", api);
    await userEvent.setup().click(await screen.findByRole("button", { name: "Cửa hàng giá trị cao nhất" }));
    await waitFor(() => expect(api.ask).toHaveBeenCalledWith("Cửa hàng nào có tổng giá trị hóa đơn cao nhất?", expect.any(String)));
  });

  it("names the sample questions without their ids and offers only those that suit the demo", async () => {
    open("node2", fakeApi());
    const group = await screen.findByRole("group", { name: "Câu hỏi mẫu" });
    const names = within(group).getAllByRole("button").map((b) => b.textContent);
    expect(names).toEqual([
      "Tổng chi tiêu tháng 08/2020",
      "Số hóa đơn tháng 08/2020",
      "Ngày chi tiêu cao nhất",
      "Cửa hàng giá trị cao nhất",
    ]);
  });
});

describe("demo samples", () => {
  it("offers only the invoices that suit the demo in Node 1", async () => {
    open("node1", fakeApi());
    await screen.findByRole("button", { name: /Nhà sách Cẩm Phả, 14\/08\/2020/ });
    expect(screen.getByRole("button", { name: /MINIMART ANAN, 16\/08\/2020, 69\.000đ/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Thức Coffee, 21\/04\/2019/ })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /MINIMART ANAN, 10\/08\/2020/ })).toBeNull();
    expect(screen.queryByRole("button", { name: /^MINIMART ANAN, 16\/08\/2020$/ })).toBeNull();
  });

  it("offers only the recent-spending and store reports in Node 3", async () => {
    open("node3", fakeApi());
    await screen.findByRole("button", { name: "Chi tiêu gần đây" });
    expect(screen.getByRole("button", { name: "So sánh cửa hàng" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Tình hình VAT" })).toBeNull();
  });
});

describe("sidebar", () => {
  it("collapses to the icon rail with the same logo and remembers the choice", async () => {
    window.localStorage.clear();
    open("node1", fakeApi());
    const nav = await screen.findByRole("navigation", { name: "Điều hướng" });
    const toggle = screen.getByRole("button", { name: "Thu gọn thanh bên" });
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(toggle).toHaveAttribute("aria-controls", nav.id);
    expect(within(nav).getByText("Trích xuất hóa đơn")).toHaveClass("wide:not-sr-only");

    await userEvent.setup().click(toggle);
    expect(screen.getByRole("button", { name: "Mở thanh bên" })).toHaveAttribute("aria-expanded", "false");
    expect(within(nav).getByText("Trích xuất hóa đơn")).not.toHaveClass("wide:not-sr-only");
    expect(document.querySelector('img[src*="flexsds-icon-light"]')).not.toBeNull();
    expect(window.localStorage.getItem("flexsds.railCollapsed")).toBe("1");
  });

  it("opens collapsed when that was the last choice", async () => {
    window.localStorage.setItem("flexsds.railCollapsed", "1");
    open("node1", fakeApi());
    expect(await screen.findByRole("button", { name: "Mở thanh bên" })).toHaveAttribute("aria-expanded", "false");
    window.localStorage.clear();
  });
});

describe("endpoints and alias flow", () => {
  const ok = (url: string, model = "Qwen/Qwen2.5-7B-Instruct"): DetectResult =>
    ({ input: url, url, ok: true, code: null, message: null, platform: "modal", model_id: model, max_model_len: 8192 });
  const refused = (url: string, code: string, message: string): DetectResult =>
    ({ input: url, url, ok: false, code, message, platform: "modal", model_id: null, max_model_len: null });
  const rowOf = (name: string) => screen.getByRole("article", { name });

  it("opens on the onboarding page when no endpoint has been added", async () => {
    open("", fakeApi({ endpoints: vi.fn(async () => ({ endpoints: [] })) }));
    expect(await screen.findByRole("heading", { name: "Chưa có endpoint nào" })).toBeInTheDocument();
    const sample = screen.getByTestId("serve-sample");
    expect(sample).toHaveTextContent(/flexsds serve .*--target \S+ .*--draft \S+/);
    expect(sample).toHaveTextContent("Endpoint LLM created:");
    expect(screen.getByTestId("endpoint-summary")).toHaveTextContent("Chưa có endpoint");
  });

  it("lists endpoints with Chip, Draft model, Target model, and Hardware-Adaptive ON/OFF only", async () => {
    const endpoints = vi.fn(async () => ({ endpoints: [
      endpoint(FAST, "#1", {
        model_id: "Qwen/Qwen2.5-7B-Instruct-AWQ",
        meta: { gpu: "NVIDIA L4", draft_method: "eagle3.1", adaptive: true, draft_model: "duckhoi/qwen2.5-7b-eagle3.1-speculator" },
      }),
      endpoint(BASE, "#2", {
        model_id: "Qwen/Qwen2.5-7B-Instruct-AWQ",
        has_key: false,
        status: "down",
        status_message: "Endpoint chưa sẵn sàng (HTTP 503): GPU đang khởi động",
      }),
    ] }));
    open("endpoints", fakeApi({ endpoints }));
    const rows = await screen.findAllByRole("article");
    expect(rows.map((r) => r.getAttribute("aria-label"))).toEqual(["#1", "#2"]);
    expect(screen.queryByRole("radio")).toBeNull();
    expect(screen.queryByText(/8\.192 token/)).toBeNull();
    expect(screen.queryByText(/Modal/)).toBeNull();

    const first = rowOf("#1");
    expect(within(first).getByText("NVIDIA L4")).toBeInTheDocument();
    expect(within(first).getByText("qwen2.5-7b-eagle3.1-speculator")).toBeInTheDocument();
    expect(within(first).getByText("Qwen2.5-7B-Instruct-AWQ")).toBeInTheDocument();
    expect(within(first).getByText("ON")).toBeInTheDocument();

    const second = rowOf("#2");
    expect(within(second).getByText("OFF")).toBeInTheDocument();
    expect(within(second).getByText("Ngưng kết nối")).toBeInTheDocument();
    expect(within(second).getByTitle("GPU đang khởi động (HTTP 503)")).toBeInTheDocument();
  });

  it("suggests #1 / #2 alias when adding an endpoint and saves the custom alias", async () => {
    const modal = "https://acct--flexsds-serve.modal.run/v1";
    const local = "http://127.0.0.1:8000/v1";
    const found: Record<string, DetectResult> = {
      [modal]: ok(modal),
      [local]: { ...refused(local, "needs_tunnel", "Run `cloudflared tunnel --url http://127.0.0.1:8000`"), platform: "local" },
    };
    const detectEndpoints = vi.fn(async (urls: string[]) => ({ results: urls.map((u) => found[u]) }));
    const addEndpoints = vi.fn(async () => ({ results: [ok(modal)], saved: [endpoint("ep_0000000c", "#1")] }));
    const api = fakeApi({ endpoints: vi.fn(async () => ({ endpoints: [] })), detectEndpoints, addEndpoints });
    open("endpoints", api);
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Thêm endpoint" }));
    const drawer = screen.getByRole("dialog", { name: "Thêm endpoint" });
    const address = within(drawer).getByLabelText("Địa chỉ API");

    await user.type(address, local);
    await user.click(within(drawer).getByRole("button", { name: "Kiểm tra" }));
    expect(await within(drawer).findByText("Cần địa chỉ công khai (Tunnel)")).toBeInTheDocument();
    expect(within(drawer).getByText("cloudflared tunnel --url http://127.0.0.1:8000")).toBeInTheDocument();

    await user.clear(address);
    await user.type(address, `- API: ${modal}{Enter}`);
    expect(detectEndpoints).toHaveBeenLastCalledWith([modal], undefined);
    const aliasInput = await within(drawer).findByLabelText(`Alias cho ${modal}`);
    expect(aliasInput).toHaveValue("#1");
    await user.clear(aliasInput);
    await user.type(aliasInput, "#1 Adaptive");
    await user.click(within(drawer).getByRole("button", { name: "Thêm endpoint" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(addEndpoints).toHaveBeenCalledWith([{ url: modal, name: "#1 Adaptive", api_key: undefined }]);
  });

  it("handles API key prompt and falls back to suggested alias if left untouched", async () => {
    const url = "https://llm.example.com/v1";
    const detectEndpoints = vi.fn(async (_urls: string[], key?: string) => ({
      results: [key === "k-1" ? ok(url, "meta/llama") : refused(url, "auth_failed", "HTTP 401")],
    }));
    const addEndpoints = vi.fn(async () => ({ results: [ok(url, "meta/llama")], saved: [endpoint("ep_0000000c", "#1")] }));
    open("endpoints", fakeApi({ detectEndpoints, addEndpoints }));
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Thêm endpoint" }));
    const drawer = screen.getByRole("dialog", { name: "Thêm endpoint" });
    await user.type(within(drawer).getByLabelText("Địa chỉ API"), url);
    await user.click(within(drawer).getByRole("button", { name: "Kiểm tra" }));
    expect(await within(drawer).findByText("Endpoint yêu cầu API key (HTTP 401)")).toBeInTheDocument();
    await user.type(within(drawer).getByLabelText(`API key cho ${url}`), "k-1");
    await user.click(within(drawer).getByRole("button", { name: "Thử lại với key" }));
    expect(await within(drawer).findByLabelText(`Alias cho ${url}`)).toHaveValue("#1");
    await user.click(within(drawer).getByRole("button", { name: "Thêm endpoint" }));
    expect(addEndpoints).toHaveBeenCalledWith([{ url, name: "#1", api_key: "k-1" }]);
  });

  it("edits alias, URL and notes without baseline checkboxes, verbose hints or an API key section", async () => {
    const updateEndpoint = vi.fn(async () => ENDPOINTS[1]);
    const api = fakeApi({ updateEndpoint });
    open("endpoints", api);
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Sửa adaptive" }));
    const drawer = screen.getByRole("dialog", { name: "Chỉnh sửa endpoint" });
    expect(within(drawer).queryByText(/Model gốc/)).toBeNull();
    expect(within(drawer).queryByText(/endpoint mốc/i)).toBeNull();
    expect(within(drawer).queryByText("Xác thực")).toBeNull();
    expect(within(drawer).queryByText(/API key/)).toBeNull();
    expect(within(drawer).queryByRole("button", { name: /khóa/i })).toBeNull();
    expect(within(drawer).getByText("Cấu hình phục vụ (ghi chú)")).toBeInTheDocument();
    expect(within(drawer).getByLabelText("Alias")).toHaveFocus();

    await user.clear(within(drawer).getByLabelText("Alias"));
    await user.type(within(drawer).getByLabelText("Alias"), "#2 L4");
    await user.selectOptions(within(drawer).getByLabelText("Chip"), "NVIDIA A10");
    const decodingSelect = within(drawer).getByLabelText("Phương pháp giải mã");
    expect(within(decodingSelect).getByRole("option", { name: "EAGLE-1 (K cố định)" })).toBeInTheDocument();
    expect(within(decodingSelect).getByRole("option", { name: "EAGLE-1 (Hardware-Adaptive)" })).toBeInTheDocument();
    expect(within(decodingSelect).getByRole("option", { name: "EAGLE-2 (K cố định)" })).toBeInTheDocument();
    expect(within(decodingSelect).getByRole("option", { name: "EAGLE-2 (Hardware-Adaptive)" })).toBeInTheDocument();
    expect(within(decodingSelect).getByRole("option", { name: "EAGLE-3 (K cố định)" })).toBeInTheDocument();
    expect(within(decodingSelect).getByRole("option", { name: "EAGLE-3 (Hardware-Adaptive)" })).toBeInTheDocument();
    expect(within(decodingSelect).getByRole("option", { name: "EAGLE-3.1 (K cố định)" })).toBeInTheDocument();
    expect(within(decodingSelect).getByRole("option", { name: "EAGLE-3.1 (Hardware-Adaptive)" })).toBeInTheDocument();
    expect(within(decodingSelect).queryByRole("option", { name: /độc lập/i })).toBeNull();
    expect(within(drawer).getByLabelText("Model draft")).toBeInTheDocument();
    await user.selectOptions(decodingSelect, "EAGLE-3.1 (Hardware-Adaptive)");
    await user.click(within(drawer).getByRole("button", { name: "Lưu thay đổi" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(updateEndpoint).toHaveBeenCalledWith(FAST, {
      name: "#2 L4",
      meta: { gpu: "NVIDIA A10", draft_method: "eagle3.1" },
    });
  });

  it("offers the CLI's GPUs as chip choices and keeps any other GPU as typed text", async () => {
    const updateEndpoint = vi.fn(async () => ENDPOINTS[1]);
    open("endpoints", fakeApi({ updateEndpoint }));
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Sửa adaptive" }));
    const drawer = screen.getByRole("dialog", { name: "Chỉnh sửa endpoint" });
    const chip = within(drawer).getByLabelText("Chip");
    expect(within(chip).getAllByRole("option").map((o) => o.textContent)).toEqual(
      ["Chưa xác định", "NVIDIA T4", "NVIDIA A10", "NVIDIA L40S", "NVIDIA A100", "GPU khác…"]);
    // The fixture stores "L4", which `flexsds serve --gpu` does not offer.
    expect(chip).toHaveValue("other");
    const other = within(drawer).getByLabelText("Tên GPU khác");
    expect(other).toHaveValue("NVIDIA L4");

    await user.clear(other);
    await user.type(other, "NVIDIA GeForce RTX 4090");
    await user.click(within(drawer).getByRole("button", { name: "Lưu thay đổi" }));
    await waitFor(() => expect(updateEndpoint).toHaveBeenCalledWith(FAST, { meta: { gpu: "NVIDIA GeForce RTX 4090" } }));
  });

  it("fills the chip and decoding choices from serving_config.json, with the import button first", async () => {
    const updateEndpoint = vi.fn(async () => ENDPOINTS[0]);
    open("endpoints", fakeApi({ updateEndpoint }));
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Sửa vanilla" }));
    const drawer = screen.getByRole("dialog", { name: "Chỉnh sửa endpoint" });
    const importer = within(drawer).getByLabelText("Nhập từ serving_config.json");
    const chip = within(drawer).getByLabelText("Chip");
    expect(importer.compareDocumentPosition(chip) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    const config = {
      flexsds_version: "0.3.0", backend: "modal", target_model: "Qwen/Qwen2.5-7B-Instruct-AWQ",
      draft_model: "duckhoi/qwen2.5-7b-eagle3.1-speculator", draft_method: "eagle3", eagle_version: "3.1",
      enable_adaptive: true, target_gpu: "A100", hardware: { device_name: "NVIDIA A100" },
    };
    await user.upload(importer, new File([JSON.stringify(config)], "serving_config.json", { type: "application/json" }));
    await waitFor(() => expect(chip).toHaveValue("NVIDIA A100"));
    expect(within(drawer).getByLabelText("Phương pháp giải mã")).toHaveValue("eagle31_adaptive");
    expect(within(drawer).queryByLabelText("Tên GPU khác")).toBeNull();
    expect(within(drawer).getByLabelText("Model draft")).toBeEnabled();

    await user.selectOptions(within(drawer).getByLabelText("Phương pháp giải mã"), "Tiêu chuẩn (Vanilla)");
    expect(within(drawer).getByLabelText("Model draft")).toBeDisabled();
    // The imported draft must not be saved once the decoding is vanilla.
    await user.click(within(drawer).getByRole("button", { name: "Lưu thay đổi" }));
    await waitFor(() => expect(updateEndpoint).toHaveBeenCalledWith(BASE, {
      meta: { gpu: "NVIDIA A100", draft_method: "none", adaptive: false, target_model: "Qwen/Qwen2.5-7B-Instruct-AWQ" },
    }));
  });

  it("puts delete in the drawer footer beside cancel and still asks first", async () => {
    const api = fakeApi();
    open("endpoints", api);
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Sửa adaptive" }));
    const drawer = screen.getByRole("dialog", { name: "Chỉnh sửa endpoint" });
    expect(within(drawer).queryByText("Gỡ endpoint khỏi danh sách hiện tại.")).toBeNull();
    const footer = within(drawer).getByRole("button", { name: "Hủy" }).closest("footer")!;
    expect(within(footer).getAllByRole("button").map((b) => b.textContent)).toEqual(["Xóa endpoint", "Hủy", "Lưu thay đổi"]);

    await user.click(within(footer).getByRole("button", { name: "Xóa endpoint" }));
    const confirm = screen.getByRole("alertdialog", { name: "Xóa endpoint adaptive?" });
    await user.click(within(confirm).getByRole("button", { name: "Xóa endpoint" }));
    await waitFor(() => expect(api.deleteEndpoint).toHaveBeenCalledWith(FAST));
  });

  it("keeps polling a waking GPU until it is online", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      const waking: Endpoint = { ...ENDPOINTS[0], status: "starting", status_message: "HTTP 503" };
      const answers: Endpoint[] = [waking, { ...ENDPOINTS[0], checked_at: new Date().toISOString() }];
      const checkEndpoint = vi.fn(async () => answers.shift() ?? waking);
      open("endpoints", fakeApi({ checkEndpoint }));
      const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
      await user.click(await screen.findByRole("button", { name: "Kiểm tra vanilla" }));
      const row = rowOf("vanilla");
      expect(await within(row).findByText(/Đang khởi động GPU/)).toBeInTheDocument();
      await act(async () => {
        vi.advanceTimersByTime(20_000);
      });
      expect(await within(row).findByText("Đang chạy")).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("keeps asking a waking GPU for 15 minutes, then says it never answered", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      const waking: Endpoint = { ...ENDPOINTS[0], status: "starting", status_message: "HTTP 503" };
      const checkEndpoint = vi.fn(async () => waking);
      open("endpoints", fakeApi({ checkEndpoint }));
      const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
      await user.click(await screen.findByRole("button", { name: "Kiểm tra vanilla" }));
      const row = rowOf("vanilla");
      await act(async () => {
        await vi.advanceTimersByTimeAsync(14 * 60_000);
      });
      expect(within(row).queryByText(/Không phản hồi/)).toBeNull();
      await act(async () => {
        await vi.advanceTimersByTimeAsync(2 * 60_000);
      });
      expect(await within(row).findByText("Không phản hồi sau 15 phút.")).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("confirms before deleting an endpoint", async () => {
    const api = fakeApi();
    open("endpoints", api);
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Xóa vanilla" }));
    const confirm = screen.getByRole("alertdialog", { name: "Xóa endpoint vanilla?" });
    await user.click(within(confirm).getByRole("button", { name: "Hủy" }));
    expect(api.deleteEndpoint).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "Xóa adaptive" }));
    await user.click(within(screen.getByRole("alertdialog", { name: "Xóa endpoint adaptive?" })).getByRole("button", { name: "Xóa endpoint" }));
    await waitFor(() => expect(api.deleteEndpoint).toHaveBeenCalledWith(FAST));
  });
});

describe("node 1", () => {
  async function runNode1(job: ReturnType<typeof vi.fn>) {
    const api = fakeApi({ job });
    open("node1", api);
    const user = userEvent.setup();
    await user.upload(await screen.findByLabelText("Ảnh hóa đơn"), jpegFile());
    await user.click(screen.getByRole("button", { name: "Bắt đầu" }));
    return { api, user };
  }

  it("runs selected endpoints freely, compares against a switchable reference, and opens logs", async () => {
    const queued: Job = { ...doneJob(), status: "node1", invoice_id: null, result: {} };
    const job = vi.fn().mockResolvedValueOnce(queued).mockResolvedValueOnce(doneJob());
    const { api, user } = await runNode1(job);
    const table = await screen.findByRole("table", { name: "Bảng kết quả trích xuất" });
    expect(api.upload).toHaveBeenCalledWith(expect.any(File), [BASE, FAST]);

    const refSelect = screen.getByLabelText("Đối chiếu với");
    expect(refSelect).toHaveValue(BASE);
    const summary = screen.getByRole("table", { name: "So sánh với vanilla" });
    expect(within(summary).getByText(`${leafFields(INVOICE).length}/${leafFields(INVOICE).length} trường`)).toHaveAttribute("data-ok", "true");
    expect(summary).toHaveTextContent("Nhanh hơn 1,43×");
    expect(within(summary).getByRole("img", { name: "TPOT: adaptive 14 ms, vanilla 20 ms" })).toBeInTheDocument();
    expect(screen.getByText("Đã lưu từ adaptive")).toHaveAttribute("data-ok", "true");
    for (const small of ["Độ khớp dữ liệu", "Khớp hoàn toàn", "14 ms so với 20 ms", "JPEG hoặc PNG, tối đa 10 MB"]) expect(screen.queryByText(small)).toBeNull();

    // Switching reference endpoint flips comparison direction dynamically
    await user.selectOptions(refSelect, FAST);
    expect(screen.getByRole("table", { name: "So sánh với adaptive" })).toHaveTextContent("Chậm hơn 1,43×");

    // Expand all fields and open log drawer
    const total = leafFields(INVOICE).length;
    await user.click(screen.getByRole("button", { name: `Xem tất cả ${total} trường` }));
    expect(within(table).getAllByRole("rowheader")).toHaveLength(total);
    await user.click(screen.getByRole("button", { name: "Nhật ký" }));
    expect(screen.getByRole("dialog", { name: "Nhật ký xử lý" })).toBeInTheDocument();
  });

  it("says an image already in the database is not saved again", async () => {
    const dup = doneJob({ stored_endpoint: undefined, stored_from_fallback: undefined, already_saved: "devset-run:m0_04_001" });
    await runNode1(vi.fn().mockResolvedValue(dup));
    expect(await screen.findByText("Đã có trong cơ sở dữ liệu, không lưu thêm")).toHaveAttribute("data-ok", "false");
    expect(screen.queryByText(/Đã lưu từ/)).toBeNull();
    expect(screen.queryByRole("tab")).toBeNull();
  });

  it("shows each endpoint's JSON in the main panel, as the third view beside the field lists", async () => {
    const other = { ...INVOICE, document_type: "vat_invoice" };
    const { user } = await runNode1(vi.fn().mockResolvedValue(doneJob({
      runs: { [FAST]: run(FAST, "adaptive"), [BASE]: run(BASE, "vanilla", { payload: other }) },
    })));
    const views = await screen.findByRole("group", { name: "Chế độ hiển thị trường" });
    expect(within(views).getAllByRole("button").map((b) => b.textContent)).toEqual(
      ["Trường chính", `Tất cả (${leafFields(INVOICE).length})`, "JSON"]);
    const json = within(views).getByRole("button", { name: "JSON" });
    expect(json).toHaveAttribute("aria-pressed", "false");

    await user.click(json);
    expect(json).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.queryByRole("table", { name: "Bảng kết quả trích xuất" })).toBeNull();
    const shown = (name: string) => screen.getByRole("article", { name: `JSON của ${name}` });
    expect(JSON.parse(within(shown("adaptive")).getByText(/document_type/).textContent!)).toEqual(INVOICE);
    expect(JSON.parse(within(shown("vanilla")).getByText(/document_type/).textContent!)).toEqual(other);
    expect(shown("adaptive")).toHaveTextContent("(đã lưu)");
    expect(shown("vanilla")).not.toHaveTextContent("(đã lưu)");
    expect(screen.getByRole("table", { name: "So sánh với vanilla" })).toBeInTheDocument();

    await user.click(within(shown("vanilla")).getByRole("button", { name: "Sao chép JSON của vanilla" }));
    expect(await navigator.clipboard.readText()).toBe(JSON.stringify(other, null, 2));

    await user.click(within(views).getByRole("button", { name: "Trường chính" }));
    expect(screen.getByRole("table", { name: "Bảng kết quả trích xuất" })).toBeInTheDocument();
    expect(screen.queryByRole("article")).toBeNull();
  });

  it("says in the JSON view which endpoint gave no JSON", async () => {
    const { user } = await runNode1(vi.fn().mockResolvedValue(doneJob({
      runs: { [FAST]: run(FAST, "adaptive"), [BASE]: run(BASE, "vanilla", { valid: false, payload: null, error: "HTTP 500" }) },
    })));
    await user.click(await screen.findByRole("button", { name: "JSON" }));
    const failed = screen.getByRole("article", { name: "JSON của vanilla" });
    expect(failed).toHaveTextContent("Không có kết quả");
    expect(within(failed).queryByRole("button")).toBeNull();
  });

  it("starts a new run from the field table, also after the JSON view", async () => {
    const { user } = await runNode1(vi.fn().mockResolvedValue(doneJob()));
    await user.click(await screen.findByRole("button", { name: "JSON" }));
    expect(screen.getByRole("article", { name: "JSON của adaptive" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Bắt đầu" }));
    expect(await screen.findByRole("table", { name: "Bảng kết quả trích xuất" })).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "JSON" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.queryByRole("article")).toBeNull();
  });

  it("drops the old invoice panel and keeps its checks below the comparison", async () => {
    await runNode1(vi.fn().mockResolvedValue(doneJob({
      grounding: { checked_fields: 5, grounded_fields: 4, ungrounded_fields: ["seller.name"] },
    })));
    expect(await screen.findByText("1 trường không có trong văn bản OCR: Đơn vị bán · tên")).toHaveAttribute("data-ok", "false");
    expect(screen.getByText("Lệch tổng tiền mặt hàng")).toHaveAttribute("data-ok", "false");
    expect(screen.queryByRole("tab")).toBeNull();
    expect(screen.queryByLabelText("Chi tiết hóa đơn")).toBeNull();
  });

  it("says nothing about the item totals when they could not be checked", async () => {
    await runNode1(vi.fn().mockResolvedValue(doneJob({ item_check: { lines: [null], invoice_sum: null } })));
    await screen.findByText("Đã lưu từ adaptive");
    expect(screen.queryByText(/mặt hàng khớp|Lệch tổng tiền/)).toBeNull();
  });

  it("names the fields that differ, and shows the slower side in the summary", async () => {
    const other = { ...INVOICE, seller: { ...INVOICE.seller, name: "MINIMART" } };
    await runNode1(vi.fn().mockResolvedValue(doneJob({
      runs: { [FAST]: run(FAST, "adaptive", { payload: other, tpot_ms: 40 }), [BASE]: run(BASE, "vanilla") },
      item_check: { lines: [true], invoice_sum: true },
    })));
    const summary = await screen.findByRole("table", { name: "So sánh với vanilla" });
    const total = leafFields(INVOICE).length;
    expect(within(summary).getByText(`${total - 1}/${total} trường`)).toHaveAttribute("data-ok", "false");
    expect(summary).toHaveTextContent("Khác tại: Đơn vị bán · tên");
    expect(summary).toHaveTextContent("Chậm hơn 2×");
    expect(screen.getByText("Tổng mặt hàng khớp")).toHaveAttribute("data-ok", "true");
  });

  it("keeps the saved and checked marks when a single endpoint ran", async () => {
    await runNode1(vi.fn().mockResolvedValue(doneJob({
      endpoints: [{ endpoint_id: FAST, name: "adaptive", model_id: "m" }], baseline: null, runs: { [FAST]: run(FAST, "adaptive") },
    })));
    expect(await screen.findByText("Đã lưu từ adaptive")).toBeInTheDocument();
    expect(screen.queryByRole("table", { name: /So sánh với/ })).toBeNull();
  });

  // The real client on a scripted network: the page is tested against the errors the client really throws.
  describe("when the server cannot be reached", () => {
    const answer = (body: unknown, status = 200) => () => new Response(JSON.stringify(body), { status });
    const offline = () => {
      throw new TypeError("Failed to fetch"); // a browser without a network, or a host error page without CORS headers
    };
    const running = answer({ ...doneJob(), status: "node1", invoice_id: null, result: {} });
    const net = { reply: running as () => Response };
    const overNetwork = (reply: () => Response) => {
      net.reply = reply;
      vi.stubGlobal("fetch", vi.fn(async () => net.reply()));
      return vi.fn(createApi("https://api.example", () => "good-key-123").job);
    };
    afterEach(() => vi.unstubAllGlobals());

    it("says it is reconnecting and shows the result once the network is back", async () => {
      await runNode1(overNetwork(running));
      await screen.findByRole("list", { name: "Tiến trình xử lý" });
      net.reply = offline;
      expect(await screen.findByText(/^Đang kết nối lại máy chủ/)).toBeInTheDocument();
      net.reply = answer(doneJob());
      expect(await screen.findByText("Đã lưu từ adaptive")).toBeInTheDocument();
      expect(screen.queryByText(/kết nối/)).toBeNull();
    });

    it("says it is reconnecting also before the first answer about the job", async () => {
      await runNode1(overNetwork(offline));
      expect(await screen.findByText(/^Đang kết nối lại máy chủ/)).toBeInTheDocument();
      expect(screen.queryByText("Đang tải ảnh lên máy chủ…")).toBeNull();
      net.reply = answer(doneJob());
      expect(await screen.findByText("Đã lưu từ adaptive")).toBeInTheDocument();
    });

    it("stops when the server answers that it does not know the job", async () => {
      const job = overNetwork(answer({ detail: "Không tìm thấy job" }, 404));
      await runNode1(job);
      expect(await screen.findByText("Không tìm thấy job")).toBeInTheDocument();
      expect(job).toHaveBeenCalledTimes(1);
      expect(screen.getByRole("button", { name: "Bắt đầu" })).toBeEnabled();
    });
  });

  it("flags silent endpoints without showing informal 'Sống' status", async () => {
    const running: Job = {
      ...doneJob(), status: "node1", invoice_id: null, server_time: 200,
      result: { ...doneJob().result, runs: undefined, invoice: undefined, stored_endpoint: undefined,
        events: jobEvents().slice(0, 5).map((e) => ({ ...e, t: e.t <= 109.2 ? e.t : 110 })) },
    };
    const { user } = await runNode1(vi.fn(async () => running));
    const fast = await screen.findByTestId(`run-${FAST}`);
    expect(fast).toHaveTextContent("Không có phản hồi (1 phút 30 s)");
    await user.click(screen.getByRole("button", { name: "Nhật ký" }));
    expect(screen.queryByText("Sống")).toBeNull();
    expect(screen.getByText("Đang hoạt động")).toBeInTheDocument();
  });
});

describe("node 2", () => {
  const timed = (endpointId: string, extra: Parameters<typeof question>[0] = {}) => question({
    calls: [
      { step: "node2", endpoint: endpointId, wall_ms: endpointId === BASE ? 2600 : 2100, ttft_ms: 400, tpot_ms: endpointId === BASE ? 20 : 15, completion_tokens: 40 },
      { step: "answer", endpoint: endpointId, wall_ms: 900 },
    ],
    endpoint: { endpoint_id: endpointId, name: endpointId === BASE ? "vanilla" : "adaptive" },
    ...extra,
  });

  it("allows toggling any endpoint freely and compares against the chosen reference", async () => {
    const ask = vi.fn(async (_q: string, endpointId: string) =>
      endpointId === BASE ? timed(endpointId) : timed(endpointId, { rows: [[3912000]], answer: "Tổng chi tiêu là 3.912.000 đồng." }));
    open("node2", fakeApi({ ask }));
    const user = userEvent.setup();
    // Both endpoints are selectable (none locked)
    expect(await screen.findByRole("checkbox", { name: "vanilla" })).not.toBeDisabled();
    await user.click(screen.getByRole("button", { name: /^Tổng chi tiêu tháng 08\/2020/ }));
    await screen.findByText("Tổng chi tiêu là 3.912.000 đồng.");

    const compare = screen.getByRole("table", { name: "So sánh với vanilla" });
    expect(within(compare).getByText("Khác 1/1 dòng")).toHaveAttribute("data-ok", "false");
    expect(within(compare).getByRole("img", { name: "TPOT: adaptive 15 ms, vanilla 20 ms" })).toBeInTheDocument();
    expect(screen.queryByText("1 dòng")).toBeNull();
    expect(compare).toHaveTextContent("Nhanh hơn 1,33×");

    // Switch comparison reference to adaptive
    await user.selectOptions(screen.getByLabelText("Đối chiếu với"), FAST);
    expect(screen.getByRole("table", { name: "So sánh với adaptive" })).toHaveTextContent("Chậm hơn 1,33×");
  });

  it("opens data schema drawer", async () => {
    open("node2", fakeApi());
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Lược đồ dữ liệu" }));
    const drawer = screen.getByRole("dialog", { name: "Lược đồ dữ liệu" });
    expect(drawer).toHaveTextContent("v_invoice_facts");
    expect(drawer).not.toHaveTextContent("khung nhìn SQL");
  });
});

describe("node 3", () => {
  const written = (endpointId: string, extra: Partial<ReportResult> = {}): ReportResult => ({
    ...REPORT,
    report: { ...REPORT.report, metrics: { ttft_ms: 600, tpot_ms: endpointId === BASE ? 20 : 16, completion_tokens: 300 } },
    timings_ms: endpointId === BASE ? { data: 120, dashboard: 1900, report: 7800 } : { data: 120, dashboard: 1500, report: 6000 },
    endpoint: { endpoint_id: endpointId, name: endpointId === BASE ? "vanilla" : "adaptive" },
    ...extra,
  });

  it("generates reports and dashboard without redundant chart type suffixes", async () => {
    const report = vi.fn(async (endpointId: string) => written(endpointId));
    open("node3", fakeApi({ report }));
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Chi tiêu gần đây" }));
    const totals = await screen.findByLabelText("Tổng hợp số liệu");
    expect(totals).toHaveTextContent("3.912.548 VND");
    const compare = screen.getByRole("table", { name: "So sánh với vanilla" });
    expect(within(compare).getByText("Giống 2/2")).toHaveAttribute("data-ok", "true");
    expect(within(compare).getByText("Khớp 2/2 số")).toHaveAttribute("data-ok", "true");
    expect(within(compare).getByRole("img", { name: "TPOT: adaptive 16 ms, vanilla 20 ms" })).toBeInTheDocument();
    expect(compare).not.toHaveTextContent(/so với/);
    expect(screen.queryByText("biểu đồ cột")).toBeNull();
    expect(screen.queryByText("Số đều khớp")).toBeNull();
  });

  it("warns in the summary about other charts, unchecked numbers and a report that failed", async () => {
    const report = vi.fn(async (endpointId: string) => (endpointId === BASE ? written(endpointId) : written(endpointId, {
      dashboard: { ...REPORT.dashboard, charts: REPORT.dashboard.charts.slice(0, 2) },
      number_check: { numbers: 5, ungrounded: ["12.345"] },
    })));
    open("node3", fakeApi({ report }));
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Chi tiêu gần đây" }));
    const compare = await screen.findByRole("table", { name: "So sánh với vanilla" });
    expect(within(compare).getByText("Giống 1/2")).toHaveAttribute("data-ok", "false");
    expect(within(compare).getByText("Khớp 4/5 số")).toHaveAttribute("data-ok", "false");
  });

  it("does not call the numbers of a failed report verified", async () => {
    const report = vi.fn(async (endpointId: string) => (endpointId === BASE ? written(endpointId) : written(endpointId, {
      report: { status: "transport_error", text: "", error: "HTTP 500" }, number_check: { numbers: 0, ungrounded: [] },
    })));
    open("node3", fakeApi({ report }));
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Chi tiêu gần đây" }));
    const compare = await screen.findByRole("table", { name: "So sánh với vanilla" });
    expect(within(compare).getByText("Lỗi tạo báo cáo")).toHaveAttribute("data-ok", "false");
    expect(compare).toHaveTextContent("Chưa đủ dữ liệu");
  });

  const source = (limit: number | null, count = limit ?? 25): ReportData => ({
    scope: { limit, invoice_count: count, label: "" },
    tables: REPORT.tables.map((tbl) => (tbl.key === "kpis" ? { ...tbl, rows: [[count, 3912548, 391255, 3]] } : tbl)),
  });
  async function openSource(api: Api) {
    open("node3", api);
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Số liệu gốc" }));
    return { user, drawer: screen.getByRole("dialog", { name: "Số liệu gốc" }) };
  }

  it("shows the six source tables before any report, and follows the scope", async () => {
    const reportData = vi.fn(async (limit: number | null) => source(limit));
    const api = fakeApi({ reportData });
    const { user, drawer } = await openSource(api);
    expect(reportData).toHaveBeenCalledWith(10);
    const titles = await within(drawer).findAllByRole("heading", { level: 3 });
    expect(titles.map((h) => h.textContent)).toEqual(REPORT.tables.map((tbl) => tbl.title));
    expect(drawer).not.toHaveTextContent("bảng số liệu lấy từ cơ sở dữ liệu");

    await user.click(within(drawer).getByRole("radio", { name: "Tất cả hóa đơn" }));
    expect(reportData).toHaveBeenLastCalledWith(null);
    await waitFor(() => expect(within(within(drawer).getAllByRole("table")[0]).getAllByRole("cell")[0]).toHaveTextContent(/^25$/));

    await user.click(within(drawer).getByRole("button", { name: "Đóng" }));
    expect(screen.getByRole("radio", { name: "Tất cả hóa đơn" })).toHaveAttribute("aria-checked", "true");
    expect(api.report).not.toHaveBeenCalled();
  });

  it("drops the answer of a scope that is no longer shown", async () => {
    const answers = new Map<number | null, (data: ReportData) => void>();
    const reportData = vi.fn((limit: number | null) => new Promise<ReportData>((resolve) => {
      answers.set(limit, resolve);
    }));
    const { user, drawer } = await openSource(fakeApi({ reportData }));
    expect(within(drawer).getByText("Đang tải số liệu…")).toBeInTheDocument();
    await user.click(within(drawer).getByRole("radio", { name: "25 hóa đơn gần nhất" }));
    await act(async () => answers.get(25)!(source(25)));
    await act(async () => answers.get(10)!(source(10)));
    const [totals] = within(drawer).getAllByRole("table");
    expect(within(totals).getAllByRole("cell")[0]).toHaveTextContent(/^25$/);
    expect(within(drawer).queryByText("Đang tải số liệu…")).toBeNull();
  });

  it("says why there are no source numbers: a server error, or no invoice in the scope", async () => {
    const reportData = vi.fn()
      .mockRejectedValueOnce(new ApiError(503, "Chức năng báo cáo chưa sẵn sàng"))
      .mockResolvedValue(source(10, 0));
    const { user, drawer } = await openSource(fakeApi({ reportData }));
    expect(await within(drawer).findByRole("alert")).toHaveTextContent("Không tải được số liệu: Chức năng báo cáo chưa sẵn sàng");
    await user.click(within(drawer).getByRole("button", { name: "Đóng" }));
    await user.click(screen.getByRole("button", { name: "Số liệu gốc" }));
    const again = screen.getByRole("dialog", { name: "Số liệu gốc" });
    expect(await within(again).findByText(/Chưa có hóa đơn trong phạm vi này/)).toBeInTheDocument();
    expect(within(again).queryByRole("table")).toBeNull();
  });
});

describe("benchmark page", () => {
  it("uses Task 1/2/3 and clean result headers", async () => {
    let finish: (run: BenchRun) => void = () => undefined;
    const running: BenchRun = { ...speedRun(), status: "running", progress: { done: 8, total: 32 }, result: {} };
    const bench = vi.fn().mockResolvedValueOnce(running).mockImplementationOnce(() => new Promise<BenchRun>((resolve) => {
      finish = resolve;
    }));
    const benches = vi.fn().mockResolvedValueOnce({ runs: [] }).mockResolvedValue({ runs: [speedRun()] });
    const api = fakeApi({ bench, benches });
    open("result", api);
    const user = userEvent.setup();

    expect(await screen.findByRole("radio", { name: "Task 1" })).toBeInTheDocument();
    for (const gone of ["Trên tập hóa đơn", "Trên một hóa đơn"]) expect(screen.queryByText(gone)).toBeNull();
    expect(screen.getByRole("radio", { name: "Task 2" })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: "Task 3" })).toBeInTheDocument();
    expect(screen.queryByText(/Node 1 \(W1\)/)).toBeNull();
    expect(screen.getByRole("radiogroup", { name: "Chế độ đo" })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: "Số đo chính thức" })).toBeInTheDocument();
    expect(screen.queryByText("Chuẩn thực nghiệm")).toBeNull();
    expect(screen.queryByText("Đo trực tiếp")).toBeNull();

    await user.click(screen.getByRole("button", { name: "Bắt đầu đo" }));
    expect(api.startBench).toHaveBeenCalledWith({ kind: "speed", endpoint_ids: [BASE, FAST], workload: "W1", loads: [1, 8, 32], requests: 8, repeats: 1, warmup: 3 });
    expect(await screen.findByRole("progressbar")).toHaveAttribute("aria-valuenow", "25");

    await act(async () => finish(speedRun()));
    expect(await screen.findByRole("radio", { name: "Trên lần đo này" })).toBeInTheDocument();
    expect(screen.queryByText("Đo trực tiếp")).toBeNull();

    const heavy = screen.getByRole("group", { name: "Concurrency 8" });
    expect(heavy).toHaveTextContent("25 ms");
    expect(heavy).toHaveTextContent("Chậm hơn 1,14×");
    expect(within(heavy).queryByText("Đối chiếu")).toBeNull();
    expect(within(screen.getByRole("group", { name: "Concurrency 1" })).getByText("Nhanh hơn 1,43×")).toBeInTheDocument();

    // Switch reference endpoint dynamically
    await user.selectOptions(screen.getByLabelText("Đối chiếu với"), FAST);
    expect(within(screen.getByRole("group", { name: "Concurrency 8" })).getByText("Nhanh hơn 1,14×")).toBeInTheDocument();
  });

  // the history's date of a run, in the reader's time zone
  const dateOf = (run: BenchRun) => {
    const d = new Date(run.created_at);
    const two = (n: number) => String(n).padStart(2, "0");
    return `${two(d.getDate())}/${two(d.getMonth() + 1)} ${two(d.getHours())}:${two(d.getMinutes())}`;
  };
  const historyRows = async () => within(await screen.findByRole("region", { name: "Lịch sử đánh giá" })).findAllByRole("button");

  it("shows no result until a run is measured or picked, and dates the one picked from the history", async () => {
    open("result", fakeApi({ benches: vi.fn(async () => ({ runs: [speedRun()] })) }));
    const user = userEvent.setup();
    const [row] = await historyRows();
    expect(screen.getByText("Chưa đo")).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Concurrency 8" })).toBeNull();
    expect(row).toHaveAttribute("aria-current", "false");
    expect(screen.getByRole("radio", { name: "Trên lần đo này" })).toHaveAttribute("aria-checked", "true");

    await user.click(row);
    expect(screen.getByRole("group", { name: "Concurrency 8" })).toBeInTheDocument();
    expect(screen.queryByText("Chưa đo")).toBeNull();
    expect(row).toHaveAttribute("aria-current", "true");
    expect(screen.getByRole("radio", { name: `Lần đo ${dateOf(speedRun())}` })).toHaveAttribute("aria-checked", "true");
    expect(screen.queryByRole("radio", { name: "Trên lần đo này" })).toBeNull();
  });

  it("shows the official numbers of each GPU like a live run, one click away when nothing was measured", async () => {
    open("result", fakeApi());
    const user = userEvent.setup();
    expect(await screen.findByText("Chưa đo")).toBeInTheDocument();
    expect(screen.queryByText("Trên lý thuyết")).toBeNull();
    await user.click(screen.getByRole("radio", { name: "Số đo chính thức" }));
    expect(screen.queryByText("Chưa đo")).toBeNull();
    expect(screen.getByRole("radio", { name: "A10" })).toHaveAttribute("aria-checked", "true");
    const light = screen.getByRole("group", { name: "Concurrency 1" });
    expect(light).toHaveTextContent(/vanilla16,3 ms.*static9,3 msNhanh hơn 1,75×.*adaptive9,7 msNhanh hơn 1,68×/);
    expect([...light.querySelectorAll("i")].map((dot) => dot.style.background)).toEqual(["var(--lane-1)", "var(--lane-3)", "var(--lane-2)"]);
    expect(screen.getByRole("group", { name: "Concurrency 32" })).toHaveTextContent("Chậm hơn 1,15×");

    // the chosen metric stays when the GPU or the task changes
    await user.click(screen.getByRole("tab", { name: "Thông lượng (tok/s)" }));
    await user.click(screen.getByRole("radio", { name: "T4" }));
    expect(screen.getByRole("group", { name: "Concurrency 1" })).toHaveTextContent("32 tok/s");
    await user.click(screen.getByRole("radio", { name: "Task 3" }));
    expect(screen.getByRole("group", { name: "Concurrency 32" })).toHaveTextContent("489 tok/s");
  });

  it("measures the same concurrency levels as the CLI: 1, 8, 32 in quick mode and all six in full mode", async () => {
    const api = fakeApi();
    open("result", api);
    const user = userEvent.setup();
    const levels = await screen.findByLabelText("Mức concurrency");
    expect([...levels.children].map((x) => x.textContent)).toEqual(["1", "8", "32"]);
    await user.click(screen.getByRole("radio", { name: "Đầy đủ" }));
    expect([...levels.children].map((x) => x.textContent)).toEqual(["1", "2", "4", "8", "16", "32"]);
    await user.click(screen.getByRole("button", { name: "Bắt đầu đo" }));
    expect(api.startBench).toHaveBeenCalledWith({ kind: "speed", endpoint_ids: [BASE, FAST], workload: "W1", loads: [1, 2, 4, 8, 16, 32], requests: 8, repeats: 1, warmup: 3 });
  });

  it("keeps following a run while the server cannot be reached, and says so", async () => {
    const running: BenchRun = { ...speedRun(), status: "running", progress: { done: 8, total: 32 }, result: {} };
    const net = { reply: () => running };
    const benches = vi.fn().mockResolvedValueOnce({ runs: [] }).mockResolvedValue({ runs: [speedRun()] });
    open("result", fakeApi({ bench: vi.fn(async () => net.reply()), benches }));
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Bắt đầu đo" }));
    expect(await screen.findByRole("progressbar")).toHaveAttribute("aria-valuenow", "25");

    net.reply = () => {
      throw new ApiError(0, "Không kết nối được máy chủ");
    };
    expect(await screen.findByText(/^Đang kết nối lại máy chủ/)).toBeInTheDocument();
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "25");

    net.reply = () => speedRun();
    expect(await screen.findByRole("group", { name: "Concurrency 8" })).toBeInTheDocument();
    expect(screen.queryByText(/kết nối/)).toBeNull();
    expect(screen.getByRole("button", { name: "Bắt đầu đo" })).toBeEnabled();
  });

  it("counts every request of a saved run in the history", async () => {
    open("result", fakeApi({ benches: vi.fn(async () => ({ runs: [speedRun({ progress: { done: 96, total: 96 } })] })) }));
    const [row] = await historyRows();
    expect(row).toHaveTextContent("2 endpoint · 96 request");
  });

  it("leaves the old single-invoice runs out of the results and the history", async () => {
    const chain = { ...speedRun(), run_id: "bn_0000000000ff", kind: "chain", config: { kind: "chain", endpoint_ids: [BASE, FAST] }, result: { kind: "chain", endpoints: [] } } as unknown as BenchRun;
    open("result", fakeApi({ benches: vi.fn(async () => ({ runs: [chain, speedRun()] })) }));
    expect(await historyRows()).toHaveLength(1);
  });

  it("does not follow a single-invoice run that is still marked as running", async () => {
    const chain = { ...speedRun(), run_id: "bn_0000000000fe", kind: "chain", status: "running" } as unknown as BenchRun;
    const api = fakeApi({ benches: vi.fn(async () => ({ runs: [chain] })) });
    open("result", api);
    await screen.findByRole("button", { name: "Bắt đầu đo" });
    expect(api.bench).not.toHaveBeenCalled();
    expect(screen.queryByRole("progressbar")).toBeNull();
  });

  it("gives a colour to each endpoint of an old run, also to endpoints removed since", async () => {
    const run = speedRun();
    const renamed: Record<string, [string, string]> = { [BASE]: ["ep_gone0001", "qwen2.5-7b-vanilla"], [FAST]: ["ep_gone0002", "qwen2.5-7b-adaptive"] };
    const old = { ...run, result: { ...run.result, baseline: "ep_gone0001", cells: (run.result as SpeedResult).cells.map((c) => ({ ...c, endpoint_id: renamed[c.endpoint_id][0], name: renamed[c.endpoint_id][1] })) } } as BenchRun;
    open("result", fakeApi({ benches: vi.fn(async () => ({ runs: [old] })) }));
    await userEvent.setup().click((await historyRows())[0]);
    const picker = (await screen.findByLabelText("Đối chiếu với")).parentElement!;
    expect(picker.querySelector("i")!.style.background).toBe("var(--lane-1)");
    const light = screen.getByRole("group", { name: "Concurrency 1" });
    expect([...light.querySelectorAll("i")].map((dot) => dot.style.background)).toEqual(["var(--lane-1)", "var(--lane-2)"]);
    expect(within(light).getByText("qwen2.5-7b-adaptive")).not.toHaveClass("truncate"); // two long names must not look the same
  });
});

describe("layout on every screen size", () => {
  it("lists the five pages in a bottom bar on phones", async () => {
    open("node2", fakeApi());
    const user = userEvent.setup();
    const bar = await screen.findByRole("navigation", { name: "Chuyển trang" });
    expect(bar).toHaveClass("md:hidden");
    expect(screen.getByRole("navigation", { name: "Điều hướng" })).toHaveClass("hidden", "md:flex");
    for (const label of ["Trích xuất", "Truy vấn", "Báo cáo", "Hiệu năng", "Endpoint"]) {
      expect(within(bar).getByText(label)).toBeInTheDocument();
    }
    expect(within(bar).getByRole("link", { name: /^Truy vấn/ })).toHaveAttribute("aria-current", "page");
    await user.click(within(bar).getByRole("link", { name: /^Hiệu năng/ }));
    expect(await screen.findByRole("heading", { level: 1, name: "Đo hiệu năng" })).toBeInTheDocument();
    expect(within(bar).getByRole("link", { name: /^Hiệu năng/ })).toHaveAttribute("aria-current", "page");
  });

  it("keeps the header on one line: short status and an icon-only add button on phones", async () => {
    open("node1", fakeApi());
    const status = await screen.findByTestId("endpoint-summary");
    expect(status).toHaveAccessibleName("2/2 hoạt động");
    expect(within(status).getByText("2/2")).toBeInTheDocument();
    expect(within(status).getByText("hoạt động")).toHaveClass("max-wide:hidden");
    const add = screen.getByRole("button", { name: "Thêm endpoint" });
    expect(within(add).getByText("Thêm endpoint")).toHaveClass("max-md:hidden");
  });

  it("says it is connecting until the server answers", async () => {
    let answer!: (value: { endpoints: Endpoint[] }) => void;
    const endpoints = vi.fn(() => new Promise<{ endpoints: Endpoint[] }>((resolve) => {
      answer = resolve;
    }));
    open("node1", fakeApi({ endpoints }));
    expect(await screen.findByText("Đang kết nối máy chủ…", undefined, { timeout: 2000 })).toBeInTheDocument();
    expect(screen.getByText(/30–60 giây/)).toBeInTheDocument();
    await act(async () => answer({ endpoints: ENDPOINTS }));
    expect(await screen.findByRole("heading", { level: 1, name: "Trích xuất hóa đơn" })).toBeInTheDocument();
    expect(screen.queryByText("Đang kết nối máy chủ…")).toBeNull();
  });

  it("scales big screens up to the proportions of a 1280 px laptop", () => {
    const css = readFileSync(join(process.cwd(), "src/app/globals.css"), "utf8");
    for (const [width, zoom] of [["1408", "1.1"], ["1920", "1.5"], ["2560", "2"]]) {
      expect(css).toMatch(new RegExp(`@media \\(min-width: ${width}px\\)[^}]*zoom: ${zoom.replace(".", "\\.")};`));
    }
    const shell = readFileSync(join(process.cwd(), "src/components/Console.tsx"), "utf8");
    expect(shell).toContain("min-h-[calc(100vh/var(--z,1))]");
    expect(shell).toContain("md:h-[calc(100vh/var(--z,1))]");
    expect(shell).not.toMatch(/(min-h|md:h)-screen/);
  });

  it("keeps the line breaks of a Node 2 answer", async () => {
    open("node2", fakeApi({ ask: vi.fn(async () => question({ answer: "Các ngày:\n- 01/08: 10.000" })) }));
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: /^Tổng chi tiêu tháng 08\/2020/ }));
    const [text] = await screen.findAllByText(/Các ngày:/);
    expect(text).toHaveClass("whitespace-pre-line");
  });

  it("shows '###' lines of a Node 3 report as headings, and totals two by two with a small unit", async () => {
    const report = vi.fn(async (endpointId: string) => ({
      ...REPORT,
      report: { ...REPORT.report, text: "### Phân tích theo cửa hàng:\n1. MINIMART ANAN: 3.912.548 đồng" },
      endpoint: { endpoint_id: endpointId, name: endpointId === BASE ? "vanilla" : "adaptive" },
    }));
    open("node3", fakeApi({ report }));
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Chi tiêu gần đây" }));
    expect((await screen.findAllByRole("heading", { name: "Phân tích theo cửa hàng" }))[0]).toBeInTheDocument();
    expect(screen.queryByText(/###/)).toBeNull();
    const totals = screen.getByLabelText("Tổng hợp số liệu");
    expect(totals).toHaveClass("grid-cols-2");
    expect(totals).toHaveTextContent("3.912.548 VND");
    expect(within(totals).getAllByText("VND").length).toBeGreaterThan(0);
  });

  it("shows **bold** words of a Node 3 report as bold, headings included, and still marks unchecked numbers", async () => {
    const report = vi.fn(async (endpointId: string) => ({
      ...REPORT,
      report: { ...REPORT.report, text: "1. **Tổng số hóa đơn và tổng tiền**:\n- **Tổng tiền: 12.345 đồng**, tổng 3.912.548 đồng\n### **Nhận xét**:" },
      number_check: { numbers: 2, ungrounded: ["12.345"] },
      endpoint: { endpoint_id: endpointId, name: endpointId === BASE ? "vanilla" : "adaptive" },
    }));
    open("node3", fakeApi({ report }));
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Chi tiêu gần đây" }));
    const [bold] = await screen.findAllByText("Tổng số hóa đơn và tổng tiền");
    expect(bold.tagName).toBe("STRONG");
    expect(screen.queryByText(/\*\*/)).toBeNull();
    expect((await screen.findAllByRole("heading", { name: "Nhận xét" }))[0]).toBeInTheDocument();
    const [mark] = screen.getAllByText("12.345");
    expect(mark.tagName).toBe("MARK");
    expect(mark.closest("strong")).not.toBeNull();
  });

  it("leaves stray asterisks of a report alone", async () => {
    const report = vi.fn(async (endpointId: string) => ({
      ...REPORT,
      report: { ...REPORT.report, text: "Công thức 2 ** 3 ** 4 giữ nguyên" },
      endpoint: { endpoint_id: endpointId, name: endpointId === BASE ? "vanilla" : "adaptive" },
    }));
    open("node3", fakeApi({ report }));
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Chi tiêu gần đây" }));
    const [line] = await screen.findAllByText("Công thức 2 ** 3 ** 4 giữ nguyên");
    expect(line.querySelector("strong")).toBeNull();
  });

  it("shows whole sample names and the run button beside the endpoint choice in Node 1", async () => {
    open("node1", fakeApi());
    const sample = await screen.findByRole("button", { name: /Nhà sách Cẩm Phả, 14\/08\/2020/ });
    expect(within(sample).getByText("Nhà sách Cẩm Phả, 14/08/2020")).not.toHaveClass("truncate");
    const run = screen.getByRole("button", { name: "Bắt đầu" });
    expect(screen.getByRole("group", { name: "Chọn LLM" }).parentElement).toContainElement(run);
  });

  it("keeps the title and the panels of a page apart", async () => {
    open("node2", fakeApi());
    await screen.findByRole("heading", { level: 1, name: "Truy vấn SQL" });
    const page = document.querySelector("main > div:not([hidden])")!;
    expect(page).toHaveClass("grid", "gap-5");
    expect(page.querySelector("h1")).not.toBeNull();
  });

  it("gives the three field views of Node 1 the whole row on phones, so their names stay on one line", async () => {
    open("node1", fakeApi());
    const user = userEvent.setup();
    await user.upload(await screen.findByLabelText("Ảnh hóa đơn"), jpegFile());
    await user.click(screen.getByRole("button", { name: "Bắt đầu" }));
    const views = await screen.findByRole("group", { name: "Chế độ hiển thị trường" });
    expect(views).toHaveClass("max-sm:w-full");
    for (const button of within(views).getAllByRole("button")) expect(button).toHaveClass("whitespace-nowrap");
  });

  it("stacks each summary row where there is little room, with its column names", async () => {
    open("node2", fakeApi());
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: /^Tổng chi tiêu tháng 08\/2020/ }));
    const compare = await screen.findByRole("table", { name: "So sánh với vanilla" });
    expect(within(compare).getAllByRole("cell").map((c) => c.getAttribute("data-label"))).toEqual(["Endpoint", "Kết quả", "Tốc độ (TPOT)"]);
    for (const cell of within(compare).getAllByRole("cell")) expect(cell).toHaveClass("@max-[740px]:block", "[overflow-wrap:break-word]");
    expect(within(compare).getByText("Khớp 1/1 dòng").parentElement).toHaveClass("whitespace-nowrap"); // narrow tablets break names between letters otherwise
  });

  it("shows the benchmark metric tabs two by two on phones", async () => {
    open("result", fakeApi({ benches: vi.fn(async () => ({ runs: [speedRun()] })) }));
    const history = await screen.findByRole("region", { name: "Lịch sử đánh giá" });
    await userEvent.setup().click(await within(history).findByRole("button"));
    const tabs = await screen.findByRole("tablist", { name: "Chỉ số hiệu năng" });
    expect(tabs).toHaveClass("grid", "grid-cols-2", "sm:flex");
  });
});

describe("api client", () => {
  it("asks for the source numbers of a scope, or of all saved invoices, with the demo key", async () => {
    const fetched = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ scope: {}, tables: [] })));
    vi.stubGlobal("fetch", fetched);
    try {
      const api = createApi("https://api.example/", () => "good-key-123");
      await api.reportData(10);
      await api.reportData(null);
      expect(fetched.mock.calls.map(([url]) => url)).toEqual(["https://api.example/api/report-data?limit=10", "https://api.example/api/report-data"]);
      expect((fetched.mock.calls[0][1]!.headers as Headers).get("X-Demo-Key")).toBe("good-key-123");
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe("no secret in the frontend", () => {
  it("never references backend credentials", () => {
    const forbidden = /MODAL_PROXY_TOKEN|SUPABASE_SERVICE_KEY|DEMO_DATABASE_URL|DEMO_READER_DATABASE_URL|DEMO_KEY\b/;
    const walk = (dir: string): string[] =>
      readdirSync(dir).flatMap((name) => {
        const path = join(dir, name);
        return statSync(path).isDirectory() ? walk(path) : [path];
      });
    const offenders = walk(join(__dirname, "..")).filter(
      (path) => !path.includes("__tests__") && forbidden.test(readFileSync(path, "utf-8")),
    );
    expect(offenders).toEqual([]);
  });
});
