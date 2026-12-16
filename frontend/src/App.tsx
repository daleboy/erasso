/** Erasso web UI: batch upload, watermark removal, comparison preview, and sized downloads. */

import { useCallback, useEffect, useRef, useState } from "react";

import { CompareSlider } from "./components/CompareSlider";
import { DownloadSizePicker } from "./components/DownloadSizePicker";
import { useLocale } from "./i18n";

type Phase = "ready" | "uploading" | "processing" | "done" | "error";

interface Result {
  status: string;
  watermarks_found: number;
  job_id?: string;
  download_url?: string | null;
  error?: string;
}

interface Item {
  id: string;
  file: File;
  preview: string;
  phase: Phase;
  result?: Result;
}

let nextItemId = 1;

function triggerDownload(url: string) {
  const link = document.createElement("a");
  link.href = url;
  link.download = "";
  document.body.appendChild(link);
  link.click();
  link.remove();
}

export default function App() {
  const { locale, setLocale, copy: t } = useLocale();
  const [items, setItems] = useState<Item[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sizes, setSizes] = useState<string[]>(["original"]);
  const [dragActive, setDragActive] = useState(false);
  const itemsRef = useRef(items);

  useEffect(() => {
    itemsRef.current = items;
  }, [items]);

  useEffect(
    () => () => {
      itemsRef.current.forEach((item) => URL.revokeObjectURL(item.preview));
    },
    [],
  );

  const addFiles = useCallback((fileList: FileList | File[]) => {
    const incoming = Array.from(fileList).filter((file) => file.type.startsWith("image/"));
    if (!incoming.length) return;
    const next = incoming.map((file) => ({
      id: `item-${nextItemId++}`,
      file,
      preview: URL.createObjectURL(file),
      phase: "ready" as Phase,
    }));
    setItems((current) => [...current, ...next]);
    setSelectedId((current) => current ?? next[0].id);
    setError(null);
  }, []);

  const removeItem = (id: string) => {
    const target = itemsRef.current.find((item) => item.id === id);
    if (target) URL.revokeObjectURL(target.preview);
    setItems((current) => current.filter((item) => item.id !== id));
    setSelectedId((selected) => {
      if (selected !== id) return selected;
      const remaining = itemsRef.current.filter((item) => item.id !== id);
      return remaining[0]?.id ?? null;
    });
  };

  const clearAll = () => {
    itemsRef.current.forEach((item) => URL.revokeObjectURL(item.preview));
    setItems([]);
    setSelectedId(null);
    setError(null);
  };

  const processPending = async () => {
    const targets = itemsRef.current.filter(
      (item) => item.phase === "ready" || item.phase === "error",
    );
    if (!targets.length || busy) return;
    setBusy(true);
    setError(null);
    const ids = new Set(targets.map((item) => item.id));
    setItems((current) =>
      current.map((item) =>
        ids.has(item.id) ? { ...item, phase: "uploading", result: undefined } : item,
      ),
    );
    const form = new FormData();
    targets.forEach((item) => form.append("files", item.file, item.file.name));
    try {
      setItems((current) =>
        current.map((item) => (ids.has(item.id) ? { ...item, phase: "processing" } : item)),
      );
      const response = await fetch("/api/remove", { method: "POST", body: form });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = (await response.json()) as {
        results: Array<Partial<Result> & { error?: string }>;
      };
      setItems((current) =>
        current.map((item) => {
          const index = targets.findIndex((target) => target.id === item.id);
          if (index < 0) return item;
          const raw = payload.results[index];
          if (!raw || raw.error || !raw.status) {
            return {
              ...item,
              phase: "error",
              result: {
                status: "error",
                watermarks_found: 0,
                error: raw?.error ?? t.failed,
              },
            };
          }
          const ok = raw.status === "cleaned" || raw.status === "no_watermark";
          return {
            ...item,
            phase: ok ? "done" : "error",
            result: {
              status: raw.status,
              watermarks_found: raw.watermarks_found ?? 0,
              job_id: raw.job_id,
              download_url: raw.download_url ?? null,
              error: raw.error,
            },
          };
        }),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : t.failed);
      setItems((current) =>
        current.map((item) =>
          ids.has(item.id)
            ? {
                ...item,
                phase: "error",
                result: { status: "error", watermarks_found: 0, error: t.failed },
              }
            : item,
        ),
      );
    } finally {
      setBusy(false);
    }
  };

  const toggleSize = (size: string) => {
    setSizes((current) => {
      if (current.includes(size)) {
        const next = current.filter((item) => item !== size);
        return next.length ? next : current;
      }
      return [...current, size];
    });
  };

  const triggerSingle = (item: Item): boolean => {
    if (sizes.length !== 1) return false;
    const size = sizes[0];
    if (size === "original") {
      triggerDownload(item.result?.download_url || "");
    } else {
      triggerDownload(`/api/download-sized/${item.result?.job_id}.png?size=${size}`);
    }
    return true;
  };

  const downloadZip = async (targets: Item[]) => {
    if (!targets.length) return;
    setError(null);
    try {
      const response = await fetch("/api/download-batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          items: targets.map((item) => ({
            job_id: item.result?.job_id,
            filename: item.file.name,
          })),
          sizes,
        }),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      triggerDownload(url);
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) {
      setError(err instanceof Error ? err.message : t.failed);
    }
  };

  const downloadable = items.filter(
    (item) => item.phase === "done" && item.result?.job_id && item.result?.download_url,
  );
  const selected = items.find((item) => item.id === selectedId) ?? items[0] ?? null;
  const pending = items.filter((item) => item.phase === "ready" || item.phase === "error");
  const selectedBusy = selected
    ? selected.phase === "uploading" || selected.phase === "processing"
    : false;
  const isZip = downloadable.length > 1 || sizes.length > 1;

  const downloadOne = (item: Item) => {
    if (!item.result?.job_id) return;
    if (triggerSingle(item)) return;
    void downloadZip([item]);
  };

  const downloadAll = () => {
    if (!downloadable.length) return;
    if (downloadable.length === 1 && triggerSingle(downloadable[0])) return;
    void downloadZip(downloadable);
  };

  const statusLabel = (item: Item) => {
    if (item.phase === "ready") return t.statusReady;
    if (item.phase === "uploading") return t.statusUploading;
    if (item.phase === "processing") return t.statusProcessing;
    if (item.phase === "error") return t.statusError;
    return item.result?.status === "cleaned" ? t.statusCleaned : t.statusNoWatermark;
  };

  return (
    <div className="min-h-[100dvh] bg-[var(--canvas)] text-[var(--ink)]">
      <header className="border-b border-[var(--line)]">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4 sm:px-6">
          <div>
            <span className="text-base font-semibold tracking-tight">{t.brand}</span>
            <span className="ml-3 text-xs text-[var(--ink-faint)]">{t.tagline}</span>
          </div>
          <button
            type="button"
            onClick={() => setLocale(locale === "en" ? "zh-CN" : "en")}
            className="rounded-full border border-[var(--line)] bg-[var(--paper)] px-3 py-1.5 text-xs text-[var(--ink-muted)] transition-colors hover:border-[var(--line-strong)] hover:text-[var(--ink)]"
            aria-label={t.language}
          >
            {locale === "en" ? "中文" : "EN"}
          </button>
        </div>
      </header>

      <main className="mx-auto grid max-w-6xl gap-6 px-4 py-8 sm:px-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">
        <section className="min-w-0">
          <label
            className={`block cursor-pointer rounded-3xl border p-5 transition-colors ${
              dragActive
                ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                : "border-[var(--line-strong)] bg-[var(--paper)]"
            } ${busy ? "pointer-events-none opacity-60" : ""}`}
            onDragOver={(event) => {
              event.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragActive(false);
              addFiles(event.dataTransfer.files);
            }}
          >
            <input
              type="file"
              multiple
              accept="image/png,image/jpeg,image/webp"
              className="sr-only"
              disabled={busy}
              onChange={(event) => {
                if (event.target.files) addFiles(event.target.files);
                event.currentTarget.value = "";
              }}
            />
            <p className="text-sm font-medium">{t.dropTitle}</p>
            <p className="mt-1 text-xs text-[var(--ink-muted)]">{t.dropHint}</p>
          </label>

          <div className="mt-5 flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void processPending()}
              disabled={busy || !pending.length}
              className="rounded-full bg-[var(--accent)] px-4 py-2 text-sm font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-40"
            >
              {busy ? t.processing : t.process}
            </button>
            {downloadable.length > 0 && (
              <button
                type="button"
                onClick={downloadAll}
                className="rounded-full border border-[var(--line)] bg-[var(--paper)] px-4 py-2 text-sm text-[var(--ink-muted)] transition-colors hover:border-[var(--line-strong)] hover:text-[var(--ink)]"
              >
                {isZip ? t.downloadZip : t.downloadAll}
              </button>
            )}
            {items.length > 0 && (
              <button
                type="button"
                onClick={clearAll}
                disabled={busy}
                className="rounded-full px-3 py-2 text-sm text-[var(--ink-faint)] hover:text-[var(--ink)] disabled:opacity-40"
              >
                {t.clear}
              </button>
            )}
          </div>

          {error && (
            <p className="mt-4 border-l-2 border-[var(--danger)] pl-3 text-sm text-[var(--danger)]">
              {error}
            </p>
          )}

          {downloadable.length > 0 && (
            <div className="mt-4">
              <DownloadSizePicker
                selected={sizes}
                onToggle={toggleSize}
                labels={{ title: t.downloadSize, original: t.sizeOriginal, hint: t.sizeHint }}
              />
            </div>
          )}

          <div className="mt-6">
            <p className="text-[11px] font-medium uppercase tracking-[0.12em] text-[var(--ink-faint)]">
              {t.queue}
            </p>
            {items.length === 0 ? (
              <p className="mt-3 text-sm text-[var(--ink-faint)]">{t.empty}</p>
            ) : (
              <ul className="mt-3 space-y-2">
                {items.map((item) => (
                  <li
                    key={item.id}
                    className={`flex items-center gap-3 rounded-2xl border p-2.5 ${
                      selected?.id === item.id
                        ? "border-[var(--ink)] bg-[var(--paper)]"
                        : "border-[var(--line)] bg-[var(--paper)]"
                    }`}
                  >
                    <button
                      type="button"
                      className="flex min-w-0 flex-1 items-center gap-3 text-left"
                      onClick={() => setSelectedId(item.id)}
                    >
                      <img
                        src={item.preview}
                        alt=""
                        className="h-11 w-11 rounded-lg object-cover"
                      />
                      <span className="min-w-0">
                        <span className="block truncate text-sm font-medium">
                          {item.file.name}
                        </span>
                        <span className="block text-xs text-[var(--ink-muted)]">
                          {statusLabel(item)}
                          {item.result?.status === "cleaned"
                            ? ` · ${t.marksFound(item.result.watermarks_found)}`
                            : ""}
                        </span>
                      </span>
                    </button>
                    {item.phase === "done" && item.result?.job_id && (
                      <button
                        type="button"
                        onClick={() => downloadOne(item)}
                        className="rounded-full border border-[var(--line)] px-3 py-1.5 text-xs text-[var(--ink-muted)] hover:border-[var(--line-strong)] hover:text-[var(--ink)]"
                        title={t.download}
                      >
                        {t.download}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => removeItem(item.id)}
                      className="px-2 text-xs text-[var(--ink-faint)] hover:text-[var(--danger)]"
                      aria-label={`${t.remove} ${item.file.name}`}
                    >
                      ✕
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </section>

        <section className="min-w-0 self-start rounded-3xl border border-[var(--line)] bg-[var(--paper)] p-4 shadow-[0_24px_60px_-44px_rgba(31,35,32,0.5)] sm:p-6">
          <div className="mb-4 flex items-center justify-between gap-3">
            <div className="min-w-0">
              <p className="text-[11px] font-medium uppercase tracking-[0.12em] text-[var(--ink-faint)]">
                {t.preview}
              </p>
              <p className="mt-1 truncate text-sm font-medium">
                {selected?.file.name ?? t.empty}
              </p>
            </div>
            {selected && (
              <span className="shrink-0 rounded-full border border-[var(--line)] px-3 py-1 text-xs text-[var(--ink-muted)]">
                {statusLabel(selected)}
              </span>
            )}
          </div>

          {!selected ? (
            <div className="flex min-h-[320px] items-center justify-center rounded-[1.75rem] bg-[var(--paper-deep)] text-sm text-[var(--ink-faint)]">
              {t.empty}
            </div>
          ) : selected.phase === "done" &&
            selected.result?.status === "cleaned" &&
            selected.result.download_url ? (
            <CompareSlider
              key={selected.id}
              before={selected.preview}
              after={selected.result.download_url}
              filename={selected.file.name}
              labels={{
                original: t.original,
                cleaned: t.cleaned,
                leftRight: t.leftRight,
                topBottom: t.topBottom,
              }}
            />
          ) : (
            <div
              className={`scan-frame flex min-h-[320px] items-center justify-center rounded-[1.75rem] bg-[var(--paper-deep)] p-3 ${
                selectedBusy || selected.phase === "uploading" || selected.phase === "processing"
                  ? "is-processing"
                  : ""
              }`}
            >
              <img
                src={selected.preview}
                alt={selected.file.name}
                className="max-h-[62vh] w-full rounded-2xl object-contain"
              />
            </div>
          )}

          {selected?.result?.status === "error" && (
            <p className="mt-4 text-sm text-[var(--danger)]">
              {selected.result.error || t.failed}
            </p>
          )}

          {selected &&
            selected.phase === "done" &&
            selected.result?.job_id &&
            selected.result.download_url && (
              <div className="mt-5 grid gap-4 border-t border-[var(--line)] pt-4">
                <DownloadSizePicker
                  selected={sizes}
                  onToggle={toggleSize}
                  labels={{ title: t.downloadSize, original: t.sizeOriginal, hint: t.sizeHint }}
                />
                <button
                  type="button"
                  onClick={() => downloadOne(selected)}
                  className="justify-self-start rounded-full bg-[var(--ink)] px-4 py-2 text-sm font-medium text-[var(--paper)] transition-opacity hover:opacity-90"
                >
                  {isZip ? t.downloadZip : t.download}
                </button>
              </div>
            )}
        </section>
      </main>
    </div>
  );
}
