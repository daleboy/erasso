/** Erasso web UI: batch upload, watermark removal, split preview, and sized exports. */

import { useCallback, useEffect, useRef, useState } from "react";

import { SizeOptions } from "./components/SizeOptions";
import { SplitCompare } from "./components/SplitCompare";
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

let itemSequence = 1;

function saveUrl(url: string) {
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
  const [notice, setNotice] = useState<string | null>(null);
  const [sizes, setSizes] = useState<string[]>(["original"]);
  const [dragging, setDragging] = useState(false);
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
    const images = Array.from(fileList).filter((file) => file.type.startsWith("image/"));
    if (!images.length) return;
    const added = images.map((file) => ({
      id: `img-${itemSequence++}`,
      file,
      preview: URL.createObjectURL(file),
      phase: "ready" as Phase,
    }));
    setItems((current) => [...current, ...added]);
    setSelectedId(added[0].id);
    setNotice(null);
  }, []);

  const dropItem = (id: string) => {
    const target = itemsRef.current.find((item) => item.id === id);
    if (target) URL.revokeObjectURL(target.preview);
    setItems((current) => current.filter((item) => item.id !== id));
    setSelectedId((current) => {
      if (current !== id) return current;
      const remaining = itemsRef.current.filter((item) => item.id !== id);
      return remaining[0]?.id ?? null;
    });
  };

  const clearAll = () => {
    itemsRef.current.forEach((item) => URL.revokeObjectURL(item.preview));
    setItems([]);
    setSelectedId(null);
    setNotice(null);
  };

  const startCleaning = async () => {
    const targets = itemsRef.current.filter(
      (item) => item.phase === "ready" || item.phase === "error",
    );
    if (!targets.length || busy) return;
    setBusy(true);
    setNotice(null);
    setSelectedId((current) =>
      current && targets.some((target) => target.id === current) ? current : targets[0].id,
    );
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
                error: raw?.error ?? t.requestFailed,
              },
            };
          }
          const finished = raw.status === "cleaned" || raw.status === "no_watermark";
          return {
            ...item,
            phase: finished ? "done" : "error",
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
      setNotice(err instanceof Error ? err.message : t.requestFailed);
      setItems((current) =>
        current.map((item) =>
          ids.has(item.id)
            ? {
                ...item,
                phase: "error",
                result: { status: "error", watermarks_found: 0, error: t.requestFailed },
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
        const remaining = current.filter((item) => item !== size);
        return remaining.length ? remaining : current;
      }
      return [...current, size];
    });
  };

  const tryDirectDownload = (item: Item): boolean => {
    if (sizes.length !== 1) return false;
    const size = sizes[0];
    if (size === "original") {
      saveUrl(item.result?.download_url || "");
    } else {
      saveUrl(`/api/download-sized/${item.result?.job_id}.png?size=${size}`);
    }
    return true;
  };

  const downloadArchive = async (targets: Item[]) => {
    if (!targets.length) return;
    setNotice(null);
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
      saveUrl(url);
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) {
      setNotice(err instanceof Error ? err.message : t.requestFailed);
    }
  };

  const finished = items.filter(
    (item) => item.phase === "done" && item.result?.job_id && item.result?.download_url,
  );
  const selected = items.find((item) => item.id === selectedId) ?? items[0] ?? null;
  const pending = items.filter((item) => item.phase === "ready" || item.phase === "error");
  const selectedActive = selected
    ? selected.phase === "uploading" || selected.phase === "processing"
    : false;
  const archiveMode = finished.length > 1 || sizes.length > 1;

  const downloadItem = (item: Item) => {
    if (!item.result?.job_id) return;
    if (tryDirectDownload(item)) return;
    void downloadArchive([item]);
  };

  const downloadAll = () => {
    if (!finished.length) return;
    if (finished.length === 1 && tryDirectDownload(finished[0])) return;
    void downloadArchive(finished);
  };

  const phaseText = (item: Item) => {
    if (item.phase === "ready") return t.stateReady;
    if (item.phase === "uploading") return t.stateUploading;
    if (item.phase === "processing") return t.stateWorking;
    if (item.phase === "error") return t.stateFailed;
    return item.result?.status === "cleaned" ? t.stateDone : t.stateClean;
  };

  const previewReady =
    selected?.phase === "done" &&
    selected.result?.status === "cleaned" &&
    Boolean(selected.result.download_url);

  return (
    <div className="min-h-[100dvh] bg-[var(--page)] text-[var(--text)]">
      <header className="border-b border-[var(--edge)] bg-[var(--card)]">
        <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-3 px-4 sm:h-16 sm:px-6">
          <div className="flex min-w-0 items-center gap-2.5">
            <img
              src="/logo.png"
              alt=""
              className="h-9 w-9 shrink-0 rounded-xl sm:h-10 sm:w-10"
            />
            <div className="min-w-0">
              <span className="text-base font-semibold tracking-tight">{t.brand}</span>
              <span className="ml-2 hidden text-xs text-[var(--text-dim)] sm:inline">
                {t.tagline}
              </span>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setLocale(locale === "en" ? "zh-CN" : "en")}
            aria-label={t.language}
            className="inline-flex min-h-10 items-center rounded-full border border-[var(--edge)] px-3.5 text-xs text-[var(--text-mid)] transition-colors hover:border-[var(--edge-strong)] hover:text-[var(--text)]"
          >
            {locale === "en" ? "中文" : "EN"}
          </button>
        </div>
      </header>

      <main className="workspace-layout mx-auto max-w-6xl px-4 py-5 sm:px-6 sm:py-8">
        <section className="area-upload">
          <label
            className={`block cursor-pointer rounded-3xl border-2 border-dashed p-5 text-center transition-colors sm:p-6 ${
              dragging
                ? "border-[var(--brand)] bg-[var(--brand-soft)]"
                : "border-[var(--edge-strong)] bg-[var(--card)]"
            } ${busy ? "pointer-events-none opacity-60" : ""}`}
            onDragOver={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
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
            <svg
              viewBox="0 0 24 24"
              width="28"
              height="28"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
              className="mx-auto text-[var(--brand)]"
            >
              <path d="M12 16V4" />
              <path d="m7 9 5-5 5 5" />
              <path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />
            </svg>
            <p className="mt-2 text-sm font-medium sm:text-base">{t.uploadTitle}</p>
            <p className="mt-1 text-xs text-[var(--text-mid)]">{t.uploadHint}</p>
            <span className="mt-3 inline-flex min-h-10 items-center rounded-full bg-[var(--brand)] px-4 text-sm font-medium text-white">
              {t.pick}
            </span>
          </label>

          <div className="mt-4 grid grid-cols-1 gap-2 sm:flex sm:flex-wrap sm:items-center">
            <button
              type="button"
              onClick={() => void startCleaning()}
              disabled={busy || !pending.length}
              className="inline-flex min-h-11 items-center justify-center rounded-full bg-[var(--brand)] px-5 text-sm font-medium text-white transition-opacity hover:opacity-90 disabled:opacity-40"
            >
              {busy ? t.working : t.start}
            </button>
            {finished.length > 0 && (
              <button
                type="button"
                onClick={downloadAll}
                className="inline-flex min-h-11 items-center justify-center rounded-full border border-[var(--edge)] bg-[var(--card)] px-5 text-sm text-[var(--text-mid)] transition-colors hover:border-[var(--edge-strong)] hover:text-[var(--text)]"
              >
                {archiveMode ? t.downloadZip : t.downloadAll}
              </button>
            )}
            {items.length > 0 && (
              <button
                type="button"
                onClick={clearAll}
                disabled={busy}
                className="inline-flex min-h-11 items-center justify-center rounded-full px-4 text-sm text-[var(--text-dim)] transition-colors hover:text-[var(--text)] disabled:opacity-40"
              >
                {t.clearList}
              </button>
            )}
          </div>

          {notice && (
            <p
              role="alert"
              className="mt-4 rounded-xl border border-[var(--error)]/30 bg-[var(--error-soft)] px-3 py-2 text-sm text-[var(--error)]"
            >
              {notice}
            </p>
          )}
        </section>

        <section className="area-preview rounded-3xl border border-[var(--edge)] bg-[var(--card)] p-4 sm:p-5">
          <div className="mb-3 flex items-center justify-between gap-3">
            <p className="text-[11px] font-medium uppercase tracking-[0.1em] text-[var(--text-dim)]">
              {t.previewTitle}
            </p>
            {selected && (
              <span className="shrink-0 rounded-full border border-[var(--edge)] px-2.5 py-1 text-[11px] text-[var(--text-mid)]">
                {phaseText(selected)}
              </span>
            )}
          </div>

          {!selected ? (
            <div className="flex min-h-[240px] items-center justify-center rounded-2xl bg-[var(--card-soft)] px-4 text-center text-sm text-[var(--text-dim)] sm:min-h-[320px]">
              {t.previewEmpty}
            </div>
          ) : previewReady && selected.result?.download_url ? (
            <SplitCompare
              key={selected.id}
              before={selected.preview}
              after={selected.result.download_url}
              filename={selected.file.name}
              labels={{
                before: t.before,
                after: t.after,
                splitX: t.splitX,
                splitY: t.splitY,
              }}
            />
          ) : (
            <div
              className={`scan-stage flex min-h-[240px] items-center justify-center rounded-2xl bg-[var(--card-soft)] p-2 sm:min-h-[320px] sm:p-3 ${
                selectedActive ? "is-busy" : ""
              }`}
            >
              <img
                src={selected.preview}
                alt={selected.file.name}
                className="max-h-[56vh] w-full rounded-xl object-contain lg:max-h-[64vh]"
              />
            </div>
          )}

          {selected?.result?.status === "error" && (
            <p role="alert" className="mt-3 text-sm text-[var(--error)]">
              {selected.result.error || t.requestFailed}
            </p>
          )}

          {selected && previewReady && selected.result?.job_id && selected.result.download_url && (
            <div className="mt-4 grid gap-3">
              <SizeOptions
                selected={sizes}
                onToggle={toggleSize}
                labels={{
                  title: t.exportTitle,
                  keepOriginal: t.keepOriginal,
                  hint: t.exportHint,
                }}
              />
              <button
                type="button"
                onClick={() => downloadItem(selected)}
                className="inline-flex min-h-11 w-full items-center justify-center rounded-full bg-[var(--text)] px-5 text-sm font-medium text-[var(--card)] transition-opacity hover:opacity-90 sm:w-auto sm:justify-self-start"
              >
                {archiveMode ? t.downloadZip : t.download}
              </button>
            </div>
          )}
        </section>

        <section className="area-queue">
          <div className="mb-2 flex items-center justify-between">
            <p className="text-[11px] font-medium uppercase tracking-[0.1em] text-[var(--text-dim)]">
              {t.imagesTitle}
            </p>
            {items.length > 0 && (
              <span className="text-[11px] text-[var(--text-dim)]">{items.length}</span>
            )}
          </div>

          {items.length === 0 ? (
            <div className="rounded-3xl border border-[var(--edge)] bg-[var(--card)] px-4 py-6 text-center text-sm text-[var(--text-dim)]">
              {t.emptyList}
            </div>
          ) : (
            <ul className="space-y-2">
              {items.map((item) => (
                <li
                  key={item.id}
                  className={`flex items-center gap-2 rounded-2xl border p-2 transition-colors sm:gap-3 ${
                    selected?.id === item.id
                      ? "border-[var(--brand)] bg-[var(--card)]"
                      : "border-[var(--edge)] bg-[var(--card)]"
                  }`}
                >
                  <button
                    type="button"
                    className="flex min-h-12 min-w-0 flex-1 items-center gap-3 text-left"
                    onClick={() => setSelectedId(item.id)}
                  >
                    <img
                      src={item.preview}
                      alt=""
                      className="h-12 w-12 shrink-0 rounded-xl object-cover"
                    />
                    <span className="min-w-0">
                      <span className="block truncate text-sm font-medium">
                        {item.file.name}
                      </span>
                      <span className="mt-0.5 block truncate text-xs text-[var(--text-mid)]">
                        {phaseText(item)}
                        {item.result?.status === "cleaned"
                          ? ` · ${t.targetsCleaned(item.result.watermarks_found)}`
                          : ""}
                      </span>
                    </span>
                  </button>
                  {item.phase === "done" && item.result?.job_id && (
                    <button
                      type="button"
                      onClick={() => downloadItem(item)}
                      className="inline-flex min-h-10 shrink-0 items-center rounded-full border border-[var(--edge)] px-3 text-xs text-[var(--text-mid)] transition-colors hover:border-[var(--edge-strong)] hover:text-[var(--text)]"
                      title={t.download}
                    >
                      {t.download}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => dropItem(item.id)}
                    aria-label={`${t.removeItem} ${item.file.name}`}
                    className="inline-flex h-10 w-9 shrink-0 items-center justify-center rounded-full text-[var(--text-dim)] transition-colors hover:bg-[var(--error-soft)] hover:text-[var(--error)]"
                  >
                    <svg
                      viewBox="0 0 24 24"
                      width="16"
                      height="16"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      aria-hidden="true"
                    >
                      <path d="M6 6l12 12M18 6 6 18" />
                    </svg>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>
      </main>
    </div>
  );
}
