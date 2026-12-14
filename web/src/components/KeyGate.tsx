"use client";

import { KeyRound } from "lucide-react";
import { useState } from "react";

import { BrandMark, Button, FIELD, LanguageSwitcher, Notice } from "@/components/ui";
import { ApiError } from "@/lib/api";
import { useI18n } from "@/lib/i18n";

interface Props {
  verify: (key: string) => Promise<void>;
  onAccepted: (key: string) => void;
}

export default function KeyGate({ verify, onAccepted }: Props) {
  const { t } = useI18n();
  const [key, setKey] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await verify(key.trim());
      onAccepted(key.trim());
    } catch (exc) {
      setError(exc instanceof ApiError && exc.status === 401 ? t.keyWrong : (exc as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="grid min-h-[calc(100vh/var(--z,1))] place-items-center bg-rail px-4 text-[14.5px]">
      <form onSubmit={submit} className="grid w-full max-w-[420px] gap-4 rounded-2xl bg-surface p-7 text-ink shadow-[0_18px_50px_rgb(var(--shade)/0.12)] max-sm:p-5">
        <div className="flex items-start justify-between gap-2.5">
          <div className="flex items-center gap-2.5">
            <BrandMark size={36} className="ring-1 ring-line" />
            <div className="leading-tight">
              <h1 className="text-[18px] font-bold">FlexSDS Benchmark</h1>
              <p className="text-[13px] text-ink-3">{t.subtitlePtit}</p>
            </div>
          </div>
          <LanguageSwitcher />
        </div>
        <p className="text-ink-2">{t.keyPrompt}</p>
        <div className="grid gap-1.5">
          <label htmlFor="demo-key" className="text-[14px] font-semibold">{t.keyLabel}</label>
          <input
            id="demo-key"
            type="password"
            autoComplete="off"
            value={key}
            onChange={(e) => setKey(e.target.value)}
            className={`${FIELD} min-h-[42px]`}
          />
        </div>
        {error && <Notice tone="bad">{error}</Notice>}
        <Button type="submit" icon={KeyRound} loading={busy} disabled={busy || !key.trim()} className="min-h-[42px]">
          {busy ? t.keyChecking : t.keyEnter}
        </Button>
      </form>
    </main>
  );
}
