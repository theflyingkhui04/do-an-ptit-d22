"use client";

import { FileJson, Trash2 } from "lucide-react";
import { useEffect, useId, useRef, useState, type FormEvent } from "react";

import { Button, Drawer, FIELD, Notice, baseModel, cx } from "@/components/ui";
import type { Api, Endpoint, EndpointChange, EndpointNotes } from "@/lib/api";
import {
  CLI_GPUS,
  DECODING_LABELS_BY_LANG,
  decodingLabel,
  decodingOf,
  gpuChoice,
  notesFor,
  notesFromServingConfig,
  platformLabel,
  type Decoding,
} from "@/lib/endpoints";
import { localeTag } from "@/lib/format";
import { useI18n } from "@/lib/i18n";

const OTHER_GPU = "other";
const chosenGpu = (pick: string, other: string) => (pick === OTHER_GPU ? other.trim() : pick);

const field = `${FIELD} min-h-10`;
const label = "text-[14px] font-medium text-ink-2";
const legend = "mb-2 text-[15.5px] font-bold";

function Fact({ term, children, tone }: { term: string; children: React.ReactNode; tone?: "bad" }) {
  return (
    <>
      <dt className="text-ink-2">{term}</dt>
      <dd className={cx("m-0 [overflow-wrap:anywhere]", tone === "bad" && "text-bad")}>{children}</dd>
    </>
  );
}

export default function EndpointEditDrawer({ api, endpoint: e, paused, onClose, onSaved, onDelete }: {
  api: Api;
  endpoint: Endpoint;
  paused: boolean;
  onClose: () => void;
  onSaved: () => Promise<unknown>;
  onDelete: () => void;
}) {
  const { lang, t } = useI18n();
  const id = useId();
  const meta = e.meta ?? {};
  const [name, setName] = useState(e.name);
  const first = useRef<HTMLInputElement>(null);
  useEffect(() => first.current?.focus(), []);
  const [url, setUrl] = useState(e.base_url);
  const [storedGpu] = useState(() => gpuChoice(meta.gpu));
  const [gpuPick, setGpuPick] = useState(storedGpu.choice);
  const [gpuOther, setGpuOther] = useState(storedGpu.other);
  const [decoding, setDecoding] = useState<Decoding>(decodingOf(meta));
  const [draft, setDraft] = useState(meta.draft_model ?? "");
  const [target, setTarget] = useState(meta.target_model ?? "");
  const [loaded, setLoaded] = useState<{ tone: "info" | "bad"; text: string } | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const statusLabel: Record<Endpoint["status"], string> = {
    ok: t.statusOnline,
    starting: t.statusStarting,
    down: t.statusOffline,
  };

  function notes(): EndpointNotes {
    const want: EndpointNotes = {};
    const gpu = chosenGpu(gpuPick, gpuOther);
    // A stored "A10G" shows as NVIDIA A10; only a choice the user made becomes a change.
    if (gpu !== chosenGpu(storedGpu.choice, storedGpu.other)) want.gpu = gpu || null;
    const draftNow = decoding === "vanilla" ? "" : draft.trim();  // vanilla has no draft, whatever the field held
    if (decoding !== decodingOf(meta)) {
      Object.assign(want, notesFor(decoding, draftNow));
    }
    if (draftNow !== (meta.draft_model ?? "")) {
      want.draft_model = draftNow || null;
    }
    if (target.trim() !== (meta.target_model ?? "")) want.target_model = target.trim() || null;
    const stored = meta as Record<string, unknown>;
    return Object.fromEntries(Object.entries(want).filter(([k, v]) => v !== (stored[k] ?? null)));
  }

  function changes(): EndpointChange | string {
    const change: EndpointChange = {};
    if (!name.trim()) return t.aliasEmptyError;
    if (name.trim() !== e.name) change.name = name.trim();
    if (!url.trim()) return t.urlEmptyError;
    if (url.trim() !== e.base_url) change.base_url = url.trim();
    const noted = notes();
    if (Object.keys(noted).length) change.meta = noted;
    return change;
  }

  async function save(event: FormEvent) {
    event.preventDefault();
    const change = changes();
    if (typeof change === "string") {
      setError(change);
      return;
    }
    if (!Object.keys(change).length) {
      onClose();
      return;
    }
    setSaving(true);
    setError(null);
    try {
      await api.updateEndpoint(e.endpoint_id, change);
      await onSaved();
      onClose();
    } catch (exc) {
      setError((exc as Error).message);
      setSaving(false);
    }
  }

  async function readConfig(file: File | undefined) {
    if (!file) return;
    let found: ReturnType<typeof notesFromServingConfig> = null;
    try {
      found = notesFromServingConfig(JSON.parse(await file.text()));
    } catch {
      found = null;
    }
    if (!found) {
      setLoaded({ tone: "bad", text: t.invalidConfigFile });
      return;
    }
    if (found.gpu) {
      const pick = gpuChoice(found.gpu);
      setGpuPick(pick.choice);
      setGpuOther(pick.other);
    }
    setDecoding(found.decoding);
    setDraft(found.draft_model ?? "");
    if (found.target_model) setTarget(found.target_model);
    const what = [found.gpu, found.decoding ? decodingLabel(found.decoding as Exclude<Decoding, "">, lang) : null].filter(Boolean).join(" · ");
    setLoaded({ tone: "info", text: t.loadedConfigFile(what) });
  }

  const urlChanged = url.trim() !== e.base_url;
  const vanilla = decoding === "vanilla";

  return (
    <Drawer
      title={t.editEndpointTitle}
      onClose={onClose}
      paused={paused || saving}
      footer={(
        <>
          <Button variant="danger" icon={Trash2} onClick={onDelete}>{t.deleteConfirm}</Button>
          <Button variant="ghost" onClick={onClose}>{t.cancel}</Button>
          <Button type="submit" form={`${id}-form`} loading={saving} disabled={saving}>
            {saving ? (urlChanged ? t.verifyingUrl : t.saving) : t.saveChanges}
          </Button>
        </>
      )}
    >
      <form id={`${id}-form`} onSubmit={save} noValidate className="grid content-start gap-7">
        <fieldset className="grid gap-2">
          <legend className={legend}>{t.sectionInfo}</legend>
          <dl className="m-0 grid grid-cols-[max-content_minmax(0,1fr)] gap-x-5 gap-y-1.5 text-[14.5px]">
            <Fact term={t.factPlatform}>{platformLabel(e.platform, lang)}</Fact>
            <Fact term={t.factModel}>{baseModel(e)}</Fact>
            <Fact term={t.factContext}>{e.max_model_len ? t.contextTokens(e.max_model_len.toLocaleString(localeTag(lang))) : t.unknown}</Fact>
            <Fact term={t.factStatus}>{statusLabel[e.status]}</Fact>
            {e.status !== "ok" && e.status_message && (
              <Fact term={t.factDetail} tone={e.status === "down" ? "bad" : undefined}>{e.status_message}</Fact>
            )}
          </dl>
        </fieldset>

        <fieldset className="grid gap-3">
          <legend className={legend}>{t.sectionIdentity}</legend>
          <div className="grid gap-1.5">
            <label htmlFor={`${id}-name`} className={label}>{t.aliasLabel}</label>
            <input id={`${id}-name`} ref={first} value={name} maxLength={80} placeholder={t.aliasPlaceholder} onChange={(ev) => setName(ev.target.value)} className={field} />
          </div>
          <div className="grid gap-1.5">
            <label htmlFor={`${id}-url`} className={label}>{t.apiUrlLabel}</label>
            <input id={`${id}-url`} value={url} spellCheck={false} onChange={(ev) => setUrl(ev.target.value)} className={cx(field, "font-mono text-[13px]")} />
          </div>
        </fieldset>

        <fieldset className="grid gap-3">
          <legend className={legend}>{t.sectionConfig}</legend>
          <div className="grid justify-items-start gap-1.5">
            <label htmlFor={`${id}-file`} className="inline-flex min-h-[38px] cursor-pointer items-center gap-2 rounded-[10px] border border-edge bg-surface px-4 text-[14.5px] font-semibold hover:border-brand hover:text-brand has-[+input:focus-visible]:outline-2 has-[+input:focus-visible]:outline-brand">
              <FileJson aria-hidden className="size-4" /> {t.importConfig}
            </label>
            <input id={`${id}-file`} type="file" accept="application/json,.json" className="sr-only" onChange={(ev) => void readConfig(ev.target.files?.[0])} />
          </div>
          {loaded && <Notice tone={loaded.tone}>{loaded.text}</Notice>}
          <div className="grid gap-3 sm:grid-cols-[minmax(0,0.62fr)_minmax(0,1fr)]">
            <div className="grid min-w-0 content-start gap-1.5">
              <label htmlFor={`${id}-gpu`} className={label}>{t.gpuLabel}</label>
              <select id={`${id}-gpu`} value={gpuPick} onChange={(ev) => setGpuPick(ev.target.value)} className={field}>
                <option value="">{t.unknown}</option>
                {CLI_GPUS.map((g) => <option key={g} value={g}>{g}</option>)}
                <option value={OTHER_GPU}>{t.gpuOther}</option>
              </select>
              {gpuPick === OTHER_GPU && (
                <input aria-label={t.gpuOtherLabel} value={gpuOther} placeholder={t.gpuOtherPlaceholder}
                  onChange={(ev) => setGpuOther(ev.target.value)} className={field} />
              )}
            </div>
            <div className="grid min-w-0 gap-1.5">
              <label htmlFor={`${id}-decoding`} className={label}>{t.decodingLabel}</label>
              <select id={`${id}-decoding`} value={decoding} onChange={(ev) => setDecoding(ev.target.value as Decoding)} className={field}>
                <option value="">{t.unknown}</option>
                {Object.entries(DECODING_LABELS_BY_LANG[lang]).map(([value, text]) => <option key={value} value={value}>{text}</option>)}
              </select>
            </div>
          </div>
          <div className="grid gap-1.5">
            <label htmlFor={`${id}-target`} className={label}>{t.targetModelLabel}</label>
            <input id={`${id}-target`} value={target} spellCheck={false} placeholder={baseModel(e)}
              onChange={(ev) => setTarget(ev.target.value)} className={cx(field, "font-mono text-[13px]")} />
          </div>
          <div className="grid gap-1.5">
            <label htmlFor={`${id}-draft`} className={label}>{t.draftModelLabel}</label>
            <input id={`${id}-draft`} value={vanilla ? "" : draft} spellCheck={false} disabled={vanilla}
              placeholder={vanilla ? t.noDraft : "duckhoi/qwen2.5-7b-eagle3.1-speculator"}
              onChange={(ev) => setDraft(ev.target.value)} className={cx(field, "font-mono text-[13px] disabled:bg-sunken disabled:text-ink-3")} />
          </div>
        </fieldset>

        {error && <Notice tone="bad">{error}</Notice>}
      </form>
    </Drawer>
  );
}
