import type { ReactNode } from "react";

interface Option<T extends string | number> {
  value: T;
  label: ReactNode;
  color?: string;
}

/** A row of toggle buttons that behaves like a radio group (one choice, arrow keys move between options). */
export function Segmented<T extends string | number>(props: {
  label: string;
  options: Option<T>[];
  value: T;
  onChange: (v: T) => void;
}) {
  const { label, options, value, onChange } = props;
  const idx = options.findIndex((o) => o.value === value);
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    e.preventDefault();
    const n = options.length;
    const next = options[(idx + (e.key === "ArrowRight" ? 1 : n - 1)) % n];
    onChange(next.value);
    const group = e.currentTarget as HTMLElement;
    requestAnimationFrame(() => (group.querySelector('[aria-checked="true"]') as HTMLElement | null)?.focus());
  };
  return (
    <div className="control">
      <span className="control-label" id={`lbl-${label}`}>{label}</span>
      <div className="segmented" role="radiogroup" aria-labelledby={`lbl-${label}`} onKeyDown={onKey}>
        {options.map((o) => {
          const on = o.value === value;
          return (
            <button
              key={String(o.value)}
              type="button"
              role="radio"
              aria-checked={on}
              tabIndex={on ? 0 : -1}
              className={on ? "seg on" : "seg"}
              style={o.color ? ({ "--chip": o.color } as React.CSSProperties) : undefined}
              onClick={() => onChange(o.value)}
            >
              {o.color && <span className="swatch" aria-hidden="true" />}
              {o.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function ThresholdSlider(props: { id: string; value: number; onChange: (v: number) => void }) {
  const { id, value, onChange } = props;
  return (
    <div className="control slider-control">
      <label className="control-label" htmlFor={id}>
        Threshold: accept an answer when the router's score is at least <strong className="tau">{value.toFixed(2)}</strong>
      </label>
      <input id={id} type="range" min={0} max={1} step={0.01} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </div>
  );
}

/** Right / wrong label that does not rely on color alone (icon + word). */
export function OutcomeBadge({ right, prefix = "actually" }: { right: boolean; prefix?: string }) {
  return (
    <span className={right ? "badge right" : "badge wrong"}>
      <span aria-hidden="true">{right ? "✓" : "✗"}</span> {prefix ? `${prefix} ` : ""}
      {right ? "right" : "wrong"}
    </span>
  );
}
