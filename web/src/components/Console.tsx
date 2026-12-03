"use client";

import { Activity, ChevronRight, Gauge, LogOut, PanelLeftClose, PanelLeftOpen, Plus, Server } from "lucide-react";
import { useCallback, useEffect, useMemo, useReducer, useState, type ReactNode } from "react";

import AddEndpointDrawer from "@/components/AddEndpointDrawer";
import EndpointsPage from "@/components/EndpointsPage";
import KeyGate from "@/components/KeyGate";
import Node1Page from "@/components/Node1Page";
import Node2Page from "@/components/Node2Page";
import Node3Page from "@/components/Node3Page";
import ResultPage from "@/components/ResultPage";
import { BrandMark, Button, LanguageSwitcher, Spinner, cx } from "@/components/ui";
import { createApi, readKey, saveKey, withUnauthorizedHandler, type Api, type Endpoint } from "@/lib/api";
import { I18nProvider, useI18n, type Lang } from "@/lib/i18n";

export type PageId = "node1" | "node2" | "node3" | "result" | "endpoints";

const PAGE_IDS: PageId[] = ["node1", "node2", "node3", "result", "endpoints"];

interface Props {
  makeApi?: (getKey: () => string | null) => Api;
  pollMs?: number;
  presetKey?: string | null;
  initialLang?: Lang;
}

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const PRESET_KEY = process.env.NEXT_PUBLIC_ACCESS_KEY || null;
const RAIL_KEY = "flexsds.railCollapsed"; // this browser's choice of a collapsed sidebar
const NAV_ID = "console-nav";

type Work = "run" | "done";
type Nav = { page: PageId | null; opened: PageId[]; work: Partial<Record<PageId, Work>> };
type NavAction = { type: "show"; page: PageId } | { type: "busy"; page: PageId; running: boolean };

// A page is built the first time it is opened and kept (hidden) afterwards, so work started on it (a Node 1 job,
// a question, a report, a GPU wake-up check) carries on while another page is open. Work that ends on a page
// you are not looking at leaves a "new result" mark until that page is opened.
function navigate(state: Nav, action: NavAction): Nav {
  const work = { ...state.work };
  if (action.type === "show") {
    if (work[action.page] === "done") delete work[action.page];
    const opened = state.opened.includes(action.page) ? state.opened : [...state.opened, action.page];
    return { page: action.page, opened, work };
  }
  if (action.running) {
    if (work[action.page] === "run") return state;
    work[action.page] = "run";
  } else {
    if (work[action.page] !== "run") return state;
    if (state.page === action.page) delete work[action.page];
    else work[action.page] = "done";
  }
  return { ...state, work };
}

function pageFromHash(): PageId | null {
  const id = window.location.hash.replace(/^#/, "");
  return PAGE_IDS.includes(id as PageId) ? (id as PageId) : null;
}

export default function Console({ makeApi, pollMs = 1500, presetKey = PRESET_KEY, initialLang }: Props) {
  return (
    <I18nProvider initialLang={initialLang}>
      <ConsoleInner makeApi={makeApi} pollMs={pollMs} presetKey={presetKey} />
    </I18nProvider>
  );
}

function ConsoleInner({ makeApi, pollMs = 1500, presetKey = PRESET_KEY }: Omit<Props, "initialLang">) {
  const [key, setKey] = useState<string | null>(null);
  const [ready, setReady] = useState(false);
  const build = useMemo(() => makeApi ?? ((getKey: () => string | null) => createApi(API_URL, getKey)), [makeApi]);
  const api = useMemo(
    () =>
      withUnauthorizedHandler(build(() => key), () => {
        saveKey(null);
        setKey(null);
      }),
    [build, key],
  );

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setKey(readKey() ?? presetKey);
    setReady(true);
  }, [presetKey]);

  if (!ready) return null;
  if (!key) {
    return (
      <KeyGate
        verify={async (candidate) => {
          await build(() => candidate).endpoints();
        }}
        onAccepted={(accepted) => {
          saveKey(accepted);
          setKey(accepted);
        }}
      />
    );
  }
  return (
    <Shell
      api={api}
      pollMs={pollMs}
      onSignOut={key === presetKey ? undefined : () => {
        saveKey(null);
        setKey(null);
      }}
    />
  );
}

function Shell({ api, pollMs, onSignOut }: { api: Api; pollMs: number; onSignOut?: () => void }) {
  const { t } = useI18n();
  const [endpoints, setEndpoints] = useState<Endpoint[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [{ page, opened, work }, dispatch] = useReducer(navigate, { page: null, opened: [], work: {} });
  const show = useCallback((next: PageId) => dispatch({ type: "show", page: next }), []);
  const onBusy = useMemo(
    () =>
      Object.fromEntries(
        PAGE_IDS.map((id) => [id, (running: boolean) => dispatch({ type: "busy", page: id, running })]),
      ) as Record<PageId, (running: boolean) => void>,
    [],
  );
  const [adding, setAdding] = useState(false);
  const [checking, setChecking] = useState(0);
  // the first answer is slow (a sleeping API server): say so instead of showing an empty page
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    if (endpoints || loadError) return;
    const timer = window.setTimeout(() => setSlow(true), 600);
    return () => window.clearTimeout(timer);
  }, [endpoints, loadError]);

  const pages: { id: PageId; label: string; short: string; step?: number; group: string; crumb: string }[] = [
    { id: "node1", label: t.pageNode1, short: t.tabNode1, step: 1, group: t.groupPipeline, crumb: t.crumbNode1 },
    { id: "node2", label: t.pageNode2, short: t.tabNode2, step: 2, group: t.groupPipeline, crumb: t.crumbNode2 },
    { id: "node3", label: t.pageNode3, short: t.tabNode3, step: 3, group: t.groupPipeline, crumb: t.crumbNode3 },
    { id: "result", label: t.pageResult, short: t.tabResult, group: t.groupEval, crumb: t.crumbResult },
    { id: "endpoints", label: t.pageEndpoints, short: t.tabEndpoints, group: t.groupSystem, crumb: t.crumbEndpoints },
  ];

  const reload = useCallback(async () => {
    try {
      const { endpoints: list } = await api.endpoints();
      setEndpoints(list);
      setLoadError(null);
      return list;
    } catch (exc) {
      setLoadError((exc as Error).message);
      return null;
    }
  }, [api]);

  useEffect(() => {
    let alive = true;
    api.endpoints().then(
      ({ endpoints: list }) => {
        if (!alive) return;
        setEndpoints(list);
        show(pageFromHash() ?? (list.length > 0 ? "node1" : "endpoints"));
      },
      (exc) => alive && setLoadError((exc as Error).message),
    );
    const onHash = () => {
      const next = pageFromHash();
      if (next) show(next);
    };
    window.addEventListener("hashchange", onHash);
    return () => {
      alive = false;
      window.removeEventListener("hashchange", onHash);
    };
  }, [api, show]);

  // The full sidebar (wide screens) can be collapsed to the icon rail; this browser remembers the choice.
  const [collapsed, setCollapsed] = useState(false);
  useEffect(() => {
    try {
      // read after mount, like the saved key and language, so the server render and hydration agree
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setCollapsed(window.localStorage.getItem(RAIL_KEY) === "1");
    } catch {
      /* storage blocked: start open */
    }
  }, []);
  const toggleRail = useCallback(() => {
    setCollapsed((was) => {
      try {
        window.localStorage.setItem(RAIL_KEY, was ? "0" : "1");
      } catch {
        /* storage blocked: the choice lasts until reload */
      }
      return !was;
    });
  }, []);
  const full = (classes: string) => (collapsed ? "" : classes); // wide-screen classes of the open sidebar

  const go = useCallback((next: PageId) => {
    show(next);
    if (window.location.hash !== `#${next}`) window.history.replaceState(null, "", `#${next}`);
    window.scrollTo?.({ top: 0 });
  }, [show]);

  const list = endpoints ?? [];
  const kept = (id: PageId, node: ReactNode) => opened.includes(id) && <div hidden={page !== id} className="grid min-w-0 gap-5">{node}</div>;
  const running = list.filter((e) => e.status === "ok").length;
  const current = pages.find((p) => p.id === page);
  const groups = [...new Set(pages.map((p) => p.group))];

  return (
    <div className={cx("min-h-[calc(100vh/var(--z,1))] text-[14.5px] leading-[1.55] md:grid md:grid-cols-[68px_minmax(0,1fr)] md:bg-[linear-gradient(to_right,var(--rail)_68px,transparent_68px)]", full("wide:grid-cols-[248px_minmax(0,1fr)] wide:bg-[linear-gradient(to_right,var(--rail)_248px,transparent_248px)]"))}>
      <nav id={NAV_ID} aria-label={t.navLabel} className={cx("hidden bg-rail text-rail-ink md:sticky md:top-0 md:flex md:h-[calc(100vh/var(--z,1))] md:flex-col md:items-stretch md:gap-5 md:overflow-y-auto md:px-2.5 md:py-[18px]", full("wide:px-3"))}>
        <div className={cx("flex shrink-0 items-center gap-2.5 md:justify-center", full("wide:justify-start wide:px-2"))}>
          <BrandMark size={32} />
          <b className={cx("hidden text-base leading-tight text-white", full("wide:block"))}>FlexSDS Benchmark</b>
        </div>
        <div className="flex gap-1 md:grid md:gap-4">
          {groups.map((group) => (
            <div key={group} className="flex gap-1 md:grid md:gap-0.5">
              <div className={cx("hidden px-2.5 pb-1.5 text-xs text-[#7d8a97]", full("wide:block"))}>{group}</div>
              {pages.filter((p) => p.group === group).map((p) => (
                <a
                  key={p.id}
                  href={`#${p.id}`}
                  aria-current={page === p.id ? "page" : undefined}
                  title={work[p.id] && page !== p.id ? `${p.label} · ${work[p.id] === "run" ? t.pageRunning : t.pageHasResult}` : p.label}
                  onClick={(event) => {
                    event.preventDefault();
                    go(p.id);
                  }}
                  className={cx(
                    "group relative flex shrink-0 items-center gap-2.5 whitespace-nowrap rounded-lg px-2.5 py-2 hover:bg-rail-active hover:text-white",
                    "md:h-10 md:justify-center md:px-0",
                    full("wide:h-auto wide:justify-start wide:px-2.5"),
                    page === p.id && "bg-rail-active font-semibold text-white",
                  )}
                >
                  {p.step ? (
                    <span
                      className={cx(
                        "grid size-5 shrink-0 place-items-center rounded-md border text-xs font-bold",
                        page === p.id ? "border-white bg-white text-rail" : "border-[#3a4a5a]",
                      )}
                    >
                      {p.step}
                    </span>
                  ) : p.id === "result" ? (
                    <Gauge aria-hidden className="size-5 shrink-0" />
                  ) : (
                    <Server aria-hidden className="size-5 shrink-0" />
                  )}
                  <span className={cx("md:sr-only", full("wide:not-sr-only"))}>{p.label}</span>
                  {work[p.id] && page !== p.id && (
                    <span
                      className={cx(
                        "size-2.5 shrink-0 rounded-full ring-2 ring-rail",
                        work[p.id] === "run" ? "bg-[#f0b44f] motion-safe:animate-pulse" : "bg-[#45c25f]",
                        "ml-1.5 md:absolute md:left-2 md:top-1 md:ml-0",
                        full("wide:static wide:ml-auto"),
                      )}
                    >
                      <span className="sr-only">{work[p.id] === "run" ? t.pageRunning : t.pageHasResult}</span>
                    </span>
                  )}
                  {p.id === "endpoints" && endpoints && (
                    <>
                      <span className={cx(work.endpoints && page !== "endpoints" ? "ml-2" : "ml-auto", "hidden rounded-md border border-[#2c3a48] px-1.5 text-[11.5px] text-[#8796a5]", full("wide:inline"))}>{list.length}</span>
                      {list.length > 0 && (
                        <span aria-hidden className={cx("absolute right-1 top-0.5 hidden min-w-4 rounded-full bg-[#3a4a5a] px-1 text-center text-[10.5px] leading-4 text-white md:block", full("wide:hidden"))}>
                          {list.length}
                        </span>
                      )}
                    </>
                  )}
                </a>
              ))}
            </div>
          ))}
        </div>
        {onSignOut && (
          <>
            <div className={cx("mt-auto hidden gap-2 rounded-xl bg-rail-active p-3 text-[13px]", full("wide:grid"))}>
              <button type="button" onClick={onSignOut} className="flex items-center gap-2 text-[#8796a5] hover:text-white">
                <LogOut aria-hidden className="size-4" /> {t.signOut}
              </button>
            </div>
            <button
              type="button"
              onClick={onSignOut}
              title={t.signOut}
              aria-label={t.signOut}
              className={cx("mt-auto hidden size-10 place-items-center self-center rounded-lg text-[#8796a5] hover:bg-rail-active hover:text-white md:grid", full("wide:hidden"))}
            >
              <LogOut aria-hidden className="size-4" />
            </button>
          </>
        )}
      </nav>

      <div className="flex min-w-0 flex-col">
        <header className="sticky top-0 z-10 flex min-h-[54px] items-center gap-2 border-b border-line bg-surface px-3 py-2 md:min-h-0 md:flex-wrap md:gap-x-3 md:gap-y-2 md:px-6 md:py-3">
          <span className="mr-auto flex min-w-0 items-center gap-2 text-[15.5px] font-bold md:hidden">
            <BrandMark size={28} className="ring-1 ring-line" />
            FlexSDS
          </span>
          <button
            type="button"
            onClick={toggleRail}
            aria-controls={NAV_ID}
            aria-expanded={!collapsed}
            aria-label={collapsed ? t.expandSidebar : t.collapseSidebar}
            title={collapsed ? t.expandSidebar : t.collapseSidebar}
            className="hidden size-9 place-items-center rounded-lg border border-line text-ink-2 hover:bg-sunken hover:text-ink wide:grid"
          >
            {collapsed ? <PanelLeftOpen aria-hidden className="size-[18px]" /> : <PanelLeftClose aria-hidden className="size-[18px]" />}
          </button>
          <div className="hidden items-center gap-2 text-[13.5px] text-ink-3 md:flex">
            <span>{current?.crumb ?? ""}</span>
            <ChevronRight aria-hidden className="size-4" />
            <b className="font-semibold text-ink">{current?.label ?? ""}</b>
          </div>
          <div className="ml-auto flex items-center gap-2 md:flex-wrap md:gap-2.5">
            <LanguageSwitcher />
            {endpoints && (
              <button
                type="button"
                onClick={() => go("endpoints")}
                aria-label={list.length === 0 ? t.noEndpointsShort : t.endpointsRunning(running, list.length)}
                className="inline-flex items-center gap-2 rounded-lg border border-line px-2.5 py-1.5 text-[13.5px] hover:bg-sunken"
                data-testid="endpoint-summary"
              >
                {checking > 0
                  ? <Spinner className="text-ink-3" />
                  : <Activity aria-hidden className={cx("size-4", running > 0 ? "text-good" : "text-ink-3")} />}
                {list.length === 0
                  ? <span className="max-md:hidden">{t.noEndpointsShort}</span>
                  : (
                    <>
                      <span className="num">{`${running}/${list.length}`}</span>
                      <span className="max-wide:hidden">{t.endpointsRunningWord}</span>
                    </>
                  )}
              </button>
            )}
            <Button icon={Plus} onClick={() => setAdding(true)} aria-label={t.addEndpoint} className="max-md:px-2.5">
              <span className="max-md:hidden">{t.addEndpoint}</span>
            </Button>
          </div>
        </header>

        <main className="grid w-full max-w-[1360px] gap-5 px-4 pb-24 pt-6 sm:px-6 md:pb-10">
          {!endpoints && !loadError && slow && (
            <div role="status" className="flex items-start gap-3.5 rounded-xl border border-line bg-surface p-[18px]">
              <Spinner className="mt-0.5 size-5 text-ink-3" />
              <div>
                <b className="block">{t.connectingTitle}</b>
                <span className="text-[13.5px] text-ink-3">{t.connectingHint}</span>
              </div>
            </div>
          )}
          {loadError && !endpoints && (
            <div role="alert" className="rounded-xl bg-bad-tint px-4 py-3 text-bad">
              {t.loadEndpointsError}: {loadError}
            </div>
          )}
          {endpoints && (
            <>
              {kept("endpoints", <EndpointsPage api={api} endpoints={list} onChange={reload} onAdd={() => setAdding(true)} onCheckingChange={setChecking} onBusy={onBusy.endpoints} />)}
              {kept("node1", <Node1Page api={api} endpoints={list} pollMs={pollMs} go={go} onBusy={onBusy.node1} />)}
              {kept("node2", <Node2Page api={api} endpoints={list} go={go} onBusy={onBusy.node2} />)}
              {kept("node3", <Node3Page api={api} endpoints={list} go={go} onBusy={onBusy.node3} />)}
              {kept("result", <ResultPage api={api} endpoints={list} pollMs={pollMs} go={go} onBusy={onBusy.result} />)}
            </>
          )}
        </main>
      </div>

      {/* phones: the five pages one tap away, always in view */}
      <nav aria-label={t.tabBarLabel} className="fixed inset-x-0 bottom-0 z-20 grid grid-cols-5 gap-0.5 border-t border-[#2c3a48] bg-rail px-1.5 pb-[calc(0.375rem+env(safe-area-inset-bottom))] pt-1.5 text-rail-ink md:hidden">
        {pages.map((p) => (
          <a
            key={p.id}
            href={`#${p.id}`}
            aria-current={page === p.id ? "page" : undefined}
            onClick={(event) => {
              event.preventDefault();
              go(p.id);
            }}
            className={cx(
              "relative grid min-h-[54px] content-center justify-items-center gap-1 rounded-lg px-0.5 py-1 text-center text-[11.5px] leading-tight",
              page === p.id && "bg-rail-active font-semibold text-white",
            )}
          >
            {p.step ? (
              <span aria-hidden className={cx("grid size-[22px] place-items-center rounded-md border text-xs font-bold", page === p.id ? "border-white bg-white text-rail" : "border-[#3a4a5a]")}>
                {p.step}
              </span>
            ) : p.id === "result" ? (
              <Gauge aria-hidden className="size-[22px]" />
            ) : (
              <Server aria-hidden className="size-[22px]" />
            )}
            <span>{p.short}</span>
            {work[p.id] && page !== p.id && (
              <span className={cx("absolute left-[calc(50%-22px)] top-0.5 size-2.5 rounded-full ring-2 ring-rail", work[p.id] === "run" ? "bg-[#f0b44f] motion-safe:animate-pulse" : "bg-[#45c25f]")}>
                <span className="sr-only">{work[p.id] === "run" ? t.pageRunning : t.pageHasResult}</span>
              </span>
            )}
            {p.id === "endpoints" && list.length > 0 && (
              <span aria-hidden className="absolute left-[calc(50%+6px)] top-0.5 min-w-4 rounded-full bg-[#3a4a5a] px-1 text-center text-[10.5px] leading-4 text-white">
                {list.length}
              </span>
            )}
          </a>
        ))}
      </nav>

      {adding && (
        <AddEndpointDrawer
          api={api}
          existingEndpoints={list}
          onClose={() => setAdding(false)}
          onSaved={async () => {
            await reload();
          }}
        />
      )}
    </div>
  );
}
