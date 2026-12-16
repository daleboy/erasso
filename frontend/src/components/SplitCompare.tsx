/** Before/after split view with horizontal and vertical axes (mask-based reveal). */

import { useCallback, useRef, useState } from "react";

type Axis = "x" | "y";

interface SplitCompareProps {
  before: string;
  after: string;
  filename: string;
  labels: {
    before: string;
    after: string;
    splitX: string;
    splitY: string;
  };
}

function DoubleChevron({ axis }: { axis: Axis }) {
  return (
    <svg
      viewBox="0 0 24 24"
      width="20"
      height="20"
      fill="none"
      stroke="currentColor"
      strokeWidth="2.2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={axis === "y" ? "rotate-90" : ""}
    >
      <path d="M9 6 4 12l5 6" />
      <path d="m15 6 5 6-5 6" />
    </svg>
  );
}

function AxisIcon({ axis }: { axis: Axis }) {
  return axis === "x" ? (
    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M4 12h16" />
      <path d="m7 9-3 3 3 3" />
      <path d="m17 9 3 3-3 3" />
    </svg>
  ) : (
    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M12 4v16" />
      <path d="m9 7 3-3 3 3" />
      <path d="m9 17 3 3 3-3" />
    </svg>
  );
}

export function SplitCompare({ before, after, filename, labels }: SplitCompareProps) {
  const stageRef = useRef<HTMLDivElement>(null);
  const [cut, setCut] = useState(50);
  const [axis, setAxis] = useState<Axis>("x");

  const updateFromPoint = useCallback(
    (clientX: number, clientY: number) => {
      const stage = stageRef.current;
      if (!stage) return;
      const rect = stage.getBoundingClientRect();
      const ratio =
        axis === "x"
          ? (clientX - rect.left) / Math.max(1, rect.width)
          : (clientY - rect.top) / Math.max(1, rect.height);
      setCut(Math.round(Math.max(0, Math.min(100, ratio * 100))));
    },
    [axis],
  );

  const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    updateFromPoint(event.clientX, event.clientY);
  };

  const onPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
    updateFromPoint(event.clientX, event.clientY);
  };

  const onKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const back = axis === "x" ? "ArrowLeft" : "ArrowUp";
    const forward = axis === "x" ? "ArrowRight" : "ArrowDown";
    if (event.key !== back && event.key !== forward) return;
    event.preventDefault();
    const delta = event.key === forward ? 4 : -4;
    setCut((value) => Math.max(0, Math.min(100, value + delta)));
  };

  const activeTab = "border-[var(--text)] bg-[var(--text)] text-[var(--card)]";
  const idleTab =
    "border-transparent text-[var(--text-mid)] hover:border-[var(--edge)] hover:text-[var(--text)]";

  return (
    <div>
      <div className="mb-3 flex items-center justify-between gap-2">
        <span className="text-xs text-[var(--text-dim)]">{filename}</span>
        <div
          className="inline-flex shrink-0 rounded-full border border-[var(--edge)] bg-[var(--card)] p-1"
          role="group"
        >
          <button
            type="button"
            onClick={() => setAxis("x")}
            aria-label={labels.splitX}
            aria-pressed={axis === "x"}
            title={labels.splitX}
            className={`inline-flex h-9 w-11 items-center justify-center rounded-full border transition-colors ${
              axis === "x" ? activeTab : idleTab
            }`}
          >
            <AxisIcon axis="x" />
          </button>
          <button
            type="button"
            onClick={() => setAxis("y")}
            aria-label={labels.splitY}
            aria-pressed={axis === "y"}
            title={labels.splitY}
            className={`inline-flex h-9 w-11 items-center justify-center rounded-full border transition-colors ${
              axis === "y" ? activeTab : idleTab
            }`}
          >
            <AxisIcon axis="y" />
          </button>
        </div>
      </div>

      <div className="split-panel overflow-hidden rounded-3xl bg-[var(--card-soft)]">
        <div
          ref={stageRef}
          data-axis={axis}
          className="split-stage"
          style={{ "--cut": `${cut}%` } as React.CSSProperties}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onKeyDown={onKeyDown}
          role="slider"
          tabIndex={0}
          aria-label={filename}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={cut}
          aria-orientation={axis === "x" ? "horizontal" : "vertical"}
        >
          <img src={before} alt={labels.before} className="split-base" draggable={false} />
          <div className="split-over" aria-hidden="true">
            <img src={after} alt="" className="split-over-img" draggable={false} />
          </div>
          <div className="split-seam" aria-hidden="true">
            <div className="split-knob">
              <DoubleChevron axis={axis} />
            </div>
          </div>

          {axis === "x" ? (
            <>
              <span className="split-tag left-3 top-3">{labels.before}</span>
              <span className="split-tag right-3 top-3">{labels.after}</span>
            </>
          ) : (
            <>
              <span className="split-tag left-3 top-3">{labels.after}</span>
              <span className="split-tag bottom-3 left-3">{labels.before}</span>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
