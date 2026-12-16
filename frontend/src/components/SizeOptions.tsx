/** Multi-select export size choices for single and batch downloads. */

const SIZE_CHOICES = [
  { id: "original", text: null },
  { id: "88x31", text: "88 × 31" },
  { id: "120x60", text: "120 × 60" },
  { id: "160x60", text: "160 × 60" },
  { id: "180x60", text: "180 × 60" },
] as const;

interface SizeOptionsProps {
  selected: readonly string[];
  onToggle: (size: string) => void;
  labels: { title: string; keepOriginal: string; hint: string };
}

export function SizeOptions({ selected, onToggle, labels }: SizeOptionsProps) {
  return (
    <fieldset className="rounded-2xl border border-[var(--edge)] bg-[var(--card)] px-3.5 py-3">
      <legend className="px-1 text-[11px] font-medium uppercase tracking-[0.1em] text-[var(--text-dim)]">
        {labels.title}
      </legend>
      <div className="mt-1 flex flex-wrap gap-2">
        {SIZE_CHOICES.map((choice) => {
          const checked = selected.includes(choice.id);
          return (
            <label
              key={choice.id}
              className={`inline-flex min-h-10 cursor-pointer items-center gap-2 rounded-full border px-3.5 text-xs transition-colors ${
                checked
                  ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--text)]"
                  : "border-[var(--edge)] text-[var(--text-mid)] hover:border-[var(--edge-strong)]"
              }`}
            >
              <input
                type="checkbox"
                className="sr-only"
                checked={checked}
                onChange={() => onToggle(choice.id)}
              />
              <span
                aria-hidden="true"
                className={`grid h-4 w-4 place-items-center rounded border text-[10px] leading-none ${
                  checked
                    ? "border-[var(--brand)] bg-[var(--brand)] text-white"
                    : "border-[var(--edge-strong)] bg-[var(--card)] text-transparent"
                }`}
              >
                ✓
              </span>
              {choice.text ?? labels.keepOriginal}
            </label>
          );
        })}
      </div>
      <p className="mt-2 text-[11px] leading-5 text-[var(--text-dim)]">{labels.hint}</p>
    </fieldset>
  );
}
