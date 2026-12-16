/** Multi-select preset download sizes shared by single and batch exports. */

const SIZE_OPTIONS = [
  { id: "original", label: null },
  { id: "88x31", label: "88 × 31" },
  { id: "120x60", label: "120 × 60" },
  { id: "160x60", label: "160 × 60" },
  { id: "180x60", label: "180 × 60" },
] as const;

interface DownloadSizePickerProps {
  selected: readonly string[];
  onToggle: (size: string) => void;
  labels: { title: string; original: string; hint: string };
}

export function DownloadSizePicker({ selected, onToggle, labels }: DownloadSizePickerProps) {
  return (
    <div className="rounded-2xl border border-[var(--line)] bg-[var(--paper)] px-3.5 py-3">
      <p className="text-[11px] font-medium uppercase tracking-[0.12em] text-[var(--ink-faint)]">
        {labels.title}
      </p>
      <div className="mt-2 flex flex-wrap gap-1.5">
        {SIZE_OPTIONS.map((size) => {
          const active = selected.includes(size.id);
          const label = size.label ?? labels.original;
          return (
            <button
              key={size.id}
              type="button"
              aria-pressed={active}
              onClick={() => onToggle(size.id)}
              className={`rounded-full border px-3 py-1.5 text-xs transition-colors ${
                active
                  ? "border-[var(--ink)] bg-[var(--ink)] text-[var(--paper)]"
                  : "border-[var(--line)] text-[var(--ink-muted)] hover:border-[var(--line-strong)] hover:text-[var(--ink)]"
              }`}
            >
              {label}
            </button>
          );
        })}
      </div>
      <p className="mt-2 text-[11px] leading-5 text-[var(--ink-faint)]">{labels.hint}</p>
    </div>
  );
}
