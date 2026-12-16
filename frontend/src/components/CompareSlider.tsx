/** Split comparison slider with left/right and top/bottom modes. */

import { useCallback, useRef, useState } from "react";

type Axis = "x" | "y";

interface CompareSliderProps {
  before: string;
  after: string;
  filename: string;
  labels: {
    original: string;
    cleaned: string;
    leftRight: string;
    topBottom: string;
  };
}

export function CompareSlider({ before, after, filename, labels }: CompareSliderProps) {
  const frameRef = useRef<HTMLDivElement>(null);
  const [split, setSplit] = useState(50);
  const [axis, setAxis] = useState<Axis>("x");

  const setFromPointer = useCallback(
    (clientX: number, clientY: number) => {
      if (!frameRef.current) return;
      const bounds = frameRef.current.getBoundingClientRect();
      const next =
        axis === "x"
          ? ((clientX - bounds.left) / bounds.width) * 100
          : ((clientY - bounds.top) / bounds.height) * 100;
      setSplit(Math.max(0, Math.min(100, next)));
    },
    [axis],
  );

  const handlePointerDown = useCallback(
    (event: React.PointerEvent<HTMLDivElement>) => {
      event.preventDefault();
      event.currentTarget.setPointerCapture(event.pointerId);
      setFromPointer(event.clientX, event.clientY);
    },
    [setFromPointer],
  );

  const handlePointerMove = useCallback(
    (event: React.PointerEvent<HTMLDivElement>) => {
      if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
      setFromPointer(event.clientX, event.clientY);
    },
    [setFromPointer],
  );

  const handleKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const decrease = axis === "x" ? "ArrowLeft" : "ArrowUp";
    const increase = axis === "x" ? "ArrowRight" : "ArrowDown";
    if (event.key !== decrease && event.key !== increase) return;
    event.preventDefault();
    const step = event.key === increase ? 4 : -4;
    setSplit((current) => Math.max(0, Math.min(100, current + step)));
  };

  const activeButton = "border-[var(--ink)] bg-[var(--ink)] text-[var(--paper)]";
  const idleButton =
    "border-[var(--line)] bg-[var(--paper)] text-[var(--ink-muted)] hover:border-[var(--line-strong)] hover:text-[var(--ink)]";

  return (
    <div>
      <div className="mb-3 flex items-center justify-end gap-1.5">
        <button
          type="button"
          onClick={() => setAxis("x")}
          aria-label={labels.leftRight}
          aria-pressed={axis === "x"}
          title={labels.leftRight}
          className={`inline-flex h-9 w-9 items-center justify-center rounded-full border text-sm transition-colors ${
            axis === "x" ? activeButton : idleButton
          }`}
        >
          ↔
        </button>
        <button
          type="button"
          onClick={() => setAxis("y")}
          aria-label={labels.topBottom}
          aria-pressed={axis === "y"}
          title={labels.topBottom}
          className={`inline-flex h-9 w-9 items-center justify-center rounded-full border text-sm transition-colors ${
            axis === "y" ? activeButton : idleButton
          }`}
        >
          ↕
        </button>
      </div>

      <div className="compare-shell relative overflow-hidden rounded-[1.75rem] bg-[var(--paper-deep)] select-none">
        <div
          ref={frameRef}
          data-axis={axis}
          className="compare-frame relative"
          style={{ "--split": `${split}%` } as React.CSSProperties}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onKeyDown={handleKeyDown}
          role="slider"
          tabIndex={0}
          aria-label={filename}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(split)}
          aria-orientation={axis === "x" ? "horizontal" : "vertical"}
        >
          <img
            src={before}
            alt={labels.original}
            className="block max-h-[66vh] w-full object-contain"
            draggable={false}
          />
          <div className="compare-after" aria-hidden="true">
            <img
              src={after}
              alt=""
              className="block max-h-[66vh] w-full object-contain"
              draggable={false}
            />
          </div>
          <div className="compare-divider" aria-hidden="true">
            <div className="compare-handle">{axis === "x" ? "↔" : "↕"}</div>
          </div>

          {axis === "x" ? (
            <>
              <span className="absolute left-4 top-4 rounded-full border border-white/15 bg-[rgba(31,35,32,0.5)] px-3 py-1 text-xs text-white backdrop-blur-md">
                {labels.original}
              </span>
              <span className="absolute right-4 top-4 rounded-full border border-white/15 bg-[rgba(31,35,32,0.5)] px-3 py-1 text-xs text-white backdrop-blur-md">
                {labels.cleaned}
              </span>
            </>
          ) : (
            <>
              <span className="absolute left-4 top-4 rounded-full border border-white/15 bg-[rgba(31,35,32,0.5)] px-3 py-1 text-xs text-white backdrop-blur-md">
                {labels.cleaned}
              </span>
              <span className="absolute bottom-4 left-4 rounded-full border border-white/15 bg-[rgba(31,35,32,0.5)] px-3 py-1 text-xs text-white backdrop-blur-md">
                {labels.original}
              </span>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
