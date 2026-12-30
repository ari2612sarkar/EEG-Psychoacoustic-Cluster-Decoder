import { ReactNode } from "react";
import { useMeasure } from "../hooks";
import { CLUSTER_COLOR, GRID, INK, MUTED, seq, textOn } from "../theme";
import { Marker } from "./Marks";
import { useTipProps } from "./Tooltip";

// Charts are plain SVG laid out at 1:1 pixel scale from the measured container width, so text
// stays legible at every screen size. Every mark has a hover / focus tooltip.

const lin = (d0: number, d1: number, r0: number, r1: number) => (v: number) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);

function niceTicks(lo: number, hi: number, n = 5): number[] {
  const span = hi - lo || 1;
  const mag = 10 ** Math.floor(Math.log10(span / n));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => span / s <= n) ?? mag * 10;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

const fmtTick = (t: number) => (Math.abs(t) >= 100 ? t.toFixed(0) : String(+t.toPrecision(3)));

// ---------------------------------------------------------------- scalp map (Emotiv EPOC X montage, top view)

export const ELECTRODES: Record<string, [number, number]> = {
  AF3: [-0.27, 0.8], AF4: [0.27, 0.8], F7: [-0.7, 0.55], F8: [0.7, 0.55], F3: [-0.38, 0.55], F4: [0.38, 0.55],
  FC5: [-0.62, 0.27], FC6: [0.62, 0.27], T7: [-0.9, 0], T8: [0.9, 0], P7: [-0.7, -0.55], P8: [0.7, -0.55],
  O1: [-0.28, -0.88], O2: [0.28, -0.88],
};

export function ScalpMap({ values, color, tip, animate = false, size = 340, title }: {
  values: Record<string, number | null>; color: (v: number) => string; tip?: (ch: string, v: number | null) => ReactNode;
  animate?: boolean; size?: number; title: string;
}) {
  const tp = useTipProps();
  const C = 160, R = 128;
  const P = (x: number, y: number) => [C + x * R * 0.93, C - y * R * 0.93] as const;
  const order = ["AF3", "AF4", "F7", "F3", "F4", "F8", "FC5", "FC6", "T7", "T8", "P7", "P8", "O1", "O2"];
  return (
    <svg className="chart scalp" viewBox="0 0 320 320" width={size} style={{ width: "100%", maxWidth: size }} role="img" aria-label={title}>
      <title>{title}</title>
      <path d={`M${C - 16},${C - R + 3} L${C},${C - R - 18} L${C + 16},${C - R + 3}`} fill="#fff" stroke={INK} strokeWidth={1.6} strokeLinejoin="round" />
      <ellipse cx={C - R - 6} cy={C} rx={9} ry={24} fill="#fff" stroke={INK} strokeWidth={1.6} />
      <ellipse cx={C + R + 6} cy={C} rx={9} ry={24} fill="#fff" stroke={INK} strokeWidth={1.6} />
      <circle cx={C} cy={C} r={R} fill="#fff" stroke={INK} strokeWidth={1.6} />
      <line x1={C} y1={C - R} x2={C} y2={C + R} stroke={GRID} strokeDasharray="3 4" />
      <line x1={C - R} y1={C} x2={C + R} y2={C} stroke={GRID} strokeDasharray="3 4" />
      {order.map((ch, i) => {
        const [x, y] = P(...ELECTRODES[ch]);
        const v = values[ch];
        const fill = v == null || !Number.isFinite(v) ? "#eeefec" : color(v);
        return (
          <g key={ch} className={`electrode${animate ? " animate" : ""}`} style={animate ? { animationDelay: `${i * 45}ms` } : undefined}
            tabIndex={0} {...tp(tip ? tip(ch, v ?? null) : <b>{ch}</b>)}>
            <circle cx={x} cy={y} r={19} fill={fill} stroke="#fff" strokeWidth={2.5} />
            <circle cx={x} cy={y} r={19} fill="none" stroke={INK} strokeOpacity={0.25} strokeWidth={1} />
            <text x={x} y={y + 3.6} textAnchor="middle" fontSize={10.5} fontWeight={600} style={{ fill: textOn(fill) }}>{ch}</text>
          </g>
        );
      })}
    </svg>
  );
}

// ---------------------------------------------------------------- heatmap (natural pixel size, scrolls when too wide)

export function Heatmap({ rows, cols, values, color, format = (v) => v.toFixed(2), showText = true, tip, cell = [44, 22],
  rowLabelWidth = 64, colLabelHeight = 26, title }: {
  rows: string[]; cols: string[]; values: (number | null)[][]; color: (v: number) => string; format?: (v: number) => string;
  showText?: boolean; tip?: (r: number, c: number, v: number | null) => ReactNode; cell?: [number, number];
  rowLabelWidth?: number; colLabelHeight?: number; title: string; maxWidth?: number;
}) {
  const tp = useTipProps();
  const [cw, ch] = cell;
  const gap = Math.min(cw, ch) >= 12 ? 2 : 0;
  const W = rowLabelWidth + cols.length * cw + 2, H = colLabelHeight + rows.length * ch + 2;
  return (
    <div className="table-wrap">
      <svg className="chart" width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ maxWidth: "none" }} role="img" aria-label={title}>
        <title>{title}</title>
        {cols.map((c, j) => c && (
          <text key={c + j} x={rowLabelWidth + j * cw + cw / 2} y={colLabelHeight - 9} textAnchor="middle" className="tick">{c}</text>
        ))}
        {rows.map((r, i) => (
          <g key={r + i}>
            {r && <text x={rowLabelWidth - 8} y={colLabelHeight + i * ch + ch / 2 + 4} textAnchor="end" className="tick">{r}</text>}
            {cols.map((_, j) => {
              const v = values[i]?.[j];
              const ok = v != null && Number.isFinite(v);
              const fill = ok ? color(v as number) : "#f3f4f2";
              return (
                <g key={j} {...(tip ? tp(tip(i, j, ok ? (v as number) : null)) : {})}>
                  <rect x={rowLabelWidth + j * cw + gap / 2} y={colLabelHeight + i * ch + gap / 2} width={cw - gap} height={ch - gap}
                    rx={gap ? 2 : 0} fill={fill} />
                  {showText && ok && (
                    <text x={rowLabelWidth + j * cw + cw / 2} y={colLabelHeight + i * ch + ch / 2 + 3.8} textAnchor="middle"
                      fontSize={Math.min(11.5, ch * 0.5)} style={{ fill: textOn(fill), fontVariantNumeric: "tabular-nums" }}>
                      {format(v as number)}
                    </text>
                  )}
                </g>
              );
            })}
          </g>
        ))}
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------- dot plot (one row per category, one marker per series)

export interface DotSeries { key: string; label: string; color: string; shape: "circle" | "square" | "triangle" | "diamond"; values: Record<string, number | null>; }

export function DotPlot({ rows, series, domain, refs = [], band, title, xLabel, labelWidth = 236, rowH = 28, tip }: {
  rows: string[]; series: DotSeries[]; domain: [number, number]; refs?: { x: number; label: string }[];
  band?: [number, number]; title: string; xLabel: string; labelWidth?: number; rowH?: number;
  tip?: (row: string, s: DotSeries, v: number) => ReactNode;
}) {
  const tp = useTipProps();
  const [ref, width] = useMeasure<HTMLDivElement>();
  const lw = Math.min(labelWidth, Math.max(130, width * 0.42));
  const top = 26, bottom = 42, W = Math.max(320, width), plotW = W - lw - 16;
  const H = top + rows.length * rowH + bottom;
  const x = lin(domain[0], domain[1], lw, lw + plotW);
  const ticks = niceTicks(domain[0], domain[1], Math.max(3, Math.floor(plotW / 70)));
  const off = series.length === 1 ? [0] : series.map((_, i) => (i - (series.length - 1) / 2) * 7);
  const maxChars = Math.floor((lw - 14) / 6.9);
  return (
    <div ref={ref} className="chart-box">
      <svg className="chart" width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title}>
        <title>{title}</title>
        {band && <rect x={x(band[0])} y={top - 6} width={x(band[1]) - x(band[0])} height={rows.length * rowH + 6} fill="#eef1ef" />}
        {ticks.map((t) => (
          <g key={t}>
            <line className="gridline" x1={x(t)} x2={x(t)} y1={top - 6} y2={top + rows.length * rowH} />
            <text className="tick" x={x(t)} y={top + rows.length * rowH + 16} textAnchor="middle">{Math.round(t * 100)}%</text>
          </g>
        ))}
        <text className="axis-label" x={lw + plotW / 2} y={H - 6} textAnchor="middle">{xLabel}</text>
        {refs.map((r) => (
          <g key={r.label}>
            <line x1={x(r.x)} x2={x(r.x)} y1={top - 12} y2={top + rows.length * rowH} stroke={MUTED} strokeDasharray="4 3" />
            <text x={x(r.x) + 4} y={top - 12} fontSize={11} style={{ fill: MUTED }}>{r.label}</text>
          </g>
        ))}
        {rows.map((r, i) => {
          const cy = top + i * rowH + rowH / 2;
          return (
            <g key={r}>
              <line x1={lw} x2={lw + plotW} y1={cy} y2={cy} stroke={GRID} strokeWidth={0.7} />
              <text x={lw - 10} y={cy + 4} textAnchor="end" fontSize={12.5} style={{ fill: INK }}>
                {r.length > maxChars ? r.slice(0, maxChars - 1) + "…" : r}
                <title>{r}</title>
              </text>
              {series.map((s, k) => {
                const v = s.values[r];
                if (v == null) return null;
                return (
                  <g key={s.key} tabIndex={0} {...tp(tip ? tip(r, s, v) : <><b>{r}</b><br />{s.label}: {(v * 100).toFixed(1)}%</>)}>
                    <Marker shape={s.shape} x={x(v)} y={cy + off[k]} size={10} fill={s.color} />
                    <circle cx={x(v)} cy={cy + off[k]} r={10} fill="transparent" />
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------- vertical bars

export interface BarDatum { label: string; value: number; color?: string; err?: number; tip?: ReactNode; }

export function Bars({ data, domain, refLine, title, yLabel, height = 230, format = (v) => v.toFixed(1), barMax = 46, showValues = false }: {
  data: BarDatum[]; domain: [number, number]; refLine?: { y: number; label: string }; title: string; yLabel?: string;
  height?: number; format?: (v: number) => string; barMax?: number; showValues?: boolean;
}) {
  const tp = useTipProps();
  const [ref, width] = useMeasure<HTMLDivElement>();
  const left = 46, right = 10, top = 16, bottom = 30;
  const W = Math.max(240, Math.min(width, left + right + data.length * (barMax + 26)));
  const H = height;
  const step = (W - left - right) / Math.max(1, data.length);
  const y = lin(domain[0], domain[1], H - bottom, top);
  const bw = Math.min(barMax, step * 0.72);
  const labelEvery = step < 22 ? 2 : 1;
  return (
    <div ref={ref} className="chart-box">
      <svg className="chart" width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title}>
        <title>{title}</title>
        {niceTicks(domain[0], domain[1], 4).map((t) => (
          <g key={t}>
            <line className="gridline" x1={left} x2={W - right} y1={y(t)} y2={y(t)} />
            <text className="tick" x={left - 6} y={y(t) + 4} textAnchor="end">{format(t)}</text>
          </g>
        ))}
        {yLabel && <text className="axis-label" transform={`translate(11 ${(top + H - bottom) / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>}
        {data.map((d, i) => {
          const cx = left + i * step + step / 2;
          const y0 = y(Math.max(domain[0], 0)), y1 = y(d.value);
          const h = Math.max(0, y0 - y1);
          const r = Math.min(4, bw / 2, h);
          return (
            <g key={d.label + i} tabIndex={0} {...tp(d.tip ?? <><b>{d.label}</b>: {format(d.value)}</>)}>
              <path d={`M${cx - bw / 2},${y0} v${-(h - r)} a${r},${r} 0 0 1 ${r},${-r} h${bw - 2 * r} a${r},${r} 0 0 1 ${r},${r} v${h - r} z`}
                fill={d.color ?? "#2a78d6"} />
              {d.err != null && (
                <line x1={cx} x2={cx} y1={y(Math.max(domain[0], d.value - d.err))} y2={y(Math.min(domain[1], d.value + d.err))} stroke={INK} strokeWidth={1.3} />
              )}
              {showValues && <text x={cx} y={y1 - 6} textAnchor="middle" fontSize={11} style={{ fill: INK }}>{format(d.value)}</text>}
              {i % labelEvery === 0 && <text className="tick" x={cx} y={H - bottom + 15} textAnchor="middle">{d.label}</text>}
              <rect x={cx - step / 2} y={top} width={step} height={H - bottom - top} fill="transparent" />
            </g>
          );
        })}
        <line className="baseline" x1={left} x2={W - right} y1={y(Math.max(domain[0], 0))} y2={y(Math.max(domain[0], 0))} />
        {refLine && (
          <g>
            <line x1={left} x2={W - right} y1={y(refLine.y)} y2={y(refLine.y)} stroke={MUTED} strokeDasharray="4 3" />
            <text x={W - right} y={y(refLine.y) - 5} textAnchor="end" fontSize={11} style={{ fill: MUTED }}>{refLine.label}</text>
          </g>
        )}
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------- horizontal bars (long labels)

export function HBars({ data, domain, refLine, title, labelWidth = 330, format = (v) => `${(v * 100).toFixed(1)}%`,
  tickFormat = (v) => `${Math.round(v * 100)}%` }: {
  data: BarDatum[]; domain: [number, number]; refLine?: { x: number; label: string }; title: string; labelWidth?: number;
  format?: (v: number) => string; tickFormat?: (v: number) => string;
}) {
  const tp = useTipProps();
  const [ref, width] = useMeasure<HTMLDivElement>();
  const W = Math.max(300, width);
  const lw = Math.min(labelWidth, W * 0.5);
  const maxChars = Math.floor(lw / 6.6);
  const wrap = (label: string) => {
    const lines: string[] = [];
    for (const word of label.split(" ")) {
      if (lines.length && (lines[lines.length - 1] + " " + word).length <= maxChars) lines[lines.length - 1] += " " + word;
      else lines.push(word);
    }
    return lines;
  };
  const wrapped = data.map((d) => wrap(d.label));
  const rowH = Math.max(30, Math.max(...wrapped.map((l) => l.length)) * 14 + 12), top = 22, bottom = 26;
  const plotW = W - lw - 56, H = top + data.length * rowH + bottom;
  const x = lin(domain[0], domain[1], lw, lw + plotW);
  const ticks = niceTicks(domain[0], domain[1], Math.max(2, Math.min(4, Math.floor(plotW / 55))));
  return (
    <div ref={ref} className="chart-box">
      <svg className="chart" width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title}>
        <title>{title}</title>
        {ticks.map((t) => (
          <g key={t}>
            <line className="gridline" x1={x(t)} x2={x(t)} y1={top - 4} y2={top + data.length * rowH} />
            <text className="tick" x={x(t)} y={H - 6} textAnchor="middle">{tickFormat ? tickFormat(t) : format(t)}</text>
          </g>
        ))}
        {data.map((d, i) => {
          const cy = top + i * rowH + rowH / 2;
          const w = Math.max(0, x(d.value) - x(domain[0]));
          const r = Math.min(4, w);
          const lines = wrapped[i];
          return (
            <g key={d.label} tabIndex={0} {...tp(d.tip ?? <><b>{d.label}</b>: {format(d.value)}</>)}>
              <text x={lw - 10} y={cy + 4 - (lines.length - 1) * 7} textAnchor="end" fontSize={12} style={{ fill: INK }}>
                {lines.map((l, k) => <tspan key={k} x={lw - 10} dy={k ? 14 : 0}>{l}</tspan>)}
              </text>
              <path d={`M${x(domain[0])},${cy - 8} h${w - r} a${r},${r} 0 0 1 ${r},${r} v${16 - 2 * r} a${r},${r} 0 0 1 ${-r},${r} h${-(w - r)} z`}
                fill={d.color ?? "#2a78d6"} />
              <text x={x(domain[0]) + w + 6} y={cy + 4} fontSize={11.5} style={{ fill: INK, fontVariantNumeric: "tabular-nums" }}>{format(d.value)}</text>
            </g>
          );
        })}
        {refLine && (
          <g>
            <line x1={x(refLine.x)} x2={x(refLine.x)} y1={top - 10} y2={top + data.length * rowH} stroke={MUTED} strokeDasharray="4 3" />
            <text x={x(refLine.x) + 4} y={top - 10} fontSize={11} style={{ fill: MUTED }}>{refLine.label}</text>
          </g>
        )}
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------- histogram

export function Histogram({ counts, edges, title, xLabel, markers = [], color = "#86b6ef", format = (v) => v.toFixed(2), height = 200 }: {
  counts: number[]; edges: number[]; title: string; xLabel: string; markers?: { x: number; label: string }[];
  color?: string; format?: (v: number) => string; height?: number;
}) {
  const tp = useTipProps();
  const [ref, width] = useMeasure<HTMLDivElement>();
  const left = 40, right = 14, top = 26, bottom = 36, W = Math.max(240, width), H = height;
  const lo = Math.min(edges[0], ...markers.map((m) => m.x)), hi = Math.max(edges[edges.length - 1], ...markers.map((m) => m.x));
  const x = lin(lo, hi, left, W - right);
  const maxC = Math.max(1, ...counts);
  const y = lin(0, maxC, H - bottom, top);
  return (
    <div ref={ref} className="chart-box">
      <svg className="chart" width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title}>
        <title>{title}</title>
        {niceTicks(0, maxC, 3).map((t) => (
          <g key={t}>
            <line className="gridline" x1={left} x2={W - right} y1={y(t)} y2={y(t)} />
            <text className="tick" x={left - 6} y={y(t) + 4} textAnchor="end">{fmtTick(t)}</text>
          </g>
        ))}
        {counts.map((c, i) => {
          const x0 = x(edges[i]), x1 = x(edges[i + 1]);
          return (
            <rect key={i} x={x0 + 0.5} y={y(c)} width={Math.max(0.5, x1 - x0 - 1)} height={y(0) - y(c)} fill={color}
              {...tp(<>{format(edges[i])} to {format(edges[i + 1])}: <b>{c}</b></>)} />
          );
        })}
        <line className="baseline" x1={left} x2={W - right} y1={y(0)} y2={y(0)} />
        {niceTicks(lo, hi, Math.max(3, Math.floor(W / 80))).map((t) => (
          <text key={t} className="tick" x={x(t)} y={H - bottom + 15} textAnchor="middle">{format(t)}</text>
        ))}
        <text className="axis-label" x={(left + W - right) / 2} y={H - 4} textAnchor="middle">{xLabel}</text>
        {markers.map((m) => {
          const flip = x(m.x) > W - 100;
          return (
            <g key={m.label}>
              <line x1={x(m.x)} x2={x(m.x)} y1={top - 8} y2={y(0)} stroke={INK} strokeWidth={2} />
              <text x={x(m.x) + (flip ? -5 : 5)} y={top - 10} textAnchor={flip ? "end" : "start"} fontSize={11.5} style={{ fill: INK }}>{m.label}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------- scatter

export interface ScatterPoint { x: number; y: number; color: string; shape?: "circle" | "square" | "triangle" | "diamond"; tip?: ReactNode; }

export function Scatter({ points, labels = [], title, xLabel, yLabel, size = 7 }: {
  points: ScatterPoint[]; labels?: { x: number; y: number; text: string }[]; title: string; xLabel: string; yLabel: string; size?: number;
}) {
  const tp = useTipProps();
  const [ref, width] = useMeasure<HTMLDivElement>();
  const left = 40, right = 12, top = 12, bottom = 38, W = Math.max(240, width), H = Math.round(Math.min(380, Math.max(240, W * 0.82)));
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
  const pad = (a: number, b: number) => [a - (b - a) * 0.05, b + (b - a) * 0.05] as const;
  const [x0, x1] = pad(Math.min(...xs), Math.max(...xs)), [y0, y1] = pad(Math.min(...ys), Math.max(...ys));
  const x = lin(x0, x1, left, W - right), y = lin(y0, y1, H - bottom, top);
  return (
    <div ref={ref} className="chart-box">
      <svg className="chart" width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title}>
        <title>{title}</title>
        {niceTicks(x0, x1, 5).map((t) => (
          <g key={"x" + t}>
            <line className="gridline" x1={x(t)} x2={x(t)} y1={top} y2={H - bottom} />
            <text className="tick" x={x(t)} y={H - bottom + 15} textAnchor="middle">{fmtTick(t)}</text>
          </g>
        ))}
        {niceTicks(y0, y1, 5).map((t) => (
          <g key={"y" + t}>
            <line className="gridline" x1={left} x2={W - right} y1={y(t)} y2={y(t)} />
            <text className="tick" x={left - 6} y={y(t) + 4} textAnchor="end">{fmtTick(t)}</text>
          </g>
        ))}
        <text className="axis-label" x={(left + W - right) / 2} y={H - 4} textAnchor="middle">{xLabel}</text>
        <text className="axis-label" transform={`translate(11 ${(top + H - bottom) / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
        {points.map((p, i) => (
          <g key={i} {...(p.tip ? tp(p.tip) : {})}>
            <Marker shape={p.shape ?? "circle"} x={x(p.x)} y={y(p.y)} size={size} fill={p.color} strokeWidth={1} fillOpacity={0.85} />
          </g>
        ))}
        {labels.map((l) => (
          <g key={l.text}>
            <rect x={x(l.x) - 16} y={y(l.y) - 9} width={32} height={18} rx={3} fill="#fff" stroke={INK} strokeOpacity={0.35} />
            <text x={x(l.x)} y={y(l.y) + 4} textAnchor="middle" fontSize={11} fontWeight={650} style={{ fill: INK }}>{l.text}</text>
          </g>
        ))}
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------- strip plot on a log axis (eta squared)

export function LogStrip({ rows, refLine, title, xLabel, domain = [1e-5, 1] }: {
  rows: { label: string; values: { v: number; name: string }[] }[]; refLine?: { x: number; label: string }; title: string; xLabel: string;
  domain?: [number, number];
}) {
  const tp = useTipProps();
  const [ref, width] = useMeasure<HTMLDivElement>();
  const W = Math.max(320, width);
  const labelW = Math.min(220, W * 0.36), rowH = 54, top = 24, bottom = 38;
  const plotW = W - labelW - 20, H = top + rows.length * rowH + bottom;
  const lx = lin(Math.log10(domain[0]), Math.log10(domain[1]), labelW, labelW + plotW);
  const x = (v: number) => lx(Math.log10(Math.max(domain[0], v)));
  const decades: number[] = [];
  for (let e = Math.log10(domain[0]); e <= Math.log10(domain[1]) + 1e-9; e++) decades.push(10 ** e);
  return (
    <div ref={ref} className="chart-box">
      <svg className="chart" width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title}>
        <title>{title}</title>
        {decades.map((d) => (
          <g key={d}>
            <line className="gridline" x1={x(d)} x2={x(d)} y1={top - 6} y2={top + rows.length * rowH} />
            <text className="tick" x={x(d)} y={top + rows.length * rowH + 16} textAnchor="middle">{d >= 0.01 ? d : d.toExponential(0)}</text>
          </g>
        ))}
        <text className="axis-label" x={labelW + plotW / 2} y={H - 4} textAnchor="middle">{xLabel}</text>
        {refLine && (
          <g>
            <line x1={x(refLine.x)} x2={x(refLine.x)} y1={top - 12} y2={top + rows.length * rowH} stroke={MUTED} strokeDasharray="4 3" />
            <text x={x(refLine.x) + 4} y={top - 10} fontSize={11} style={{ fill: MUTED }}>{refLine.label}</text>
          </g>
        )}
        {rows.map((r, i) => {
          const cy = top + i * rowH + rowH / 2;
          const sorted = [...r.values].map((d) => d.v).sort((a, b) => a - b);
          const med = sorted[Math.floor(sorted.length / 2)];
          return (
            <g key={r.label}>
              <text x={labelW - 10} y={cy + 4} textAnchor="end" fontSize={12.5} style={{ fill: INK }}>{r.label}</text>
              {r.values.map((d, j) => (
                <circle key={j} cx={x(d.v)} cy={cy + (((j * 7919) % 23) / 23 - 0.5) * 24} r={4} fill="#2a78d6" fillOpacity={0.7}
                  {...tp(<><b>{d.name}</b><br />η² = {d.v.toPrecision(2)}</>)} />
              ))}
              <line x1={x(med)} x2={x(med)} y1={cy - 17} y2={cy + 17} stroke={INK} strokeWidth={2.5} />
            </g>
          );
        })}
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------- single-series line (e.g. cumulative explained variance)

export function LineChart({ ys, title, xLabel, yLabel, marks = [], domain = [0, 1], format = (v) => `${Math.round(v * 100)}%` }: {
  ys: number[]; title: string; xLabel: string; yLabel: string; marks?: { i: number; label: string }[];
  domain?: [number, number]; format?: (v: number) => string;
}) {
  const tp = useTipProps();
  const [ref, width] = useMeasure<HTMLDivElement>();
  const left = 46, right = 14, top = 14, bottom = 38, W = Math.max(240, width), H = Math.round(Math.min(320, Math.max(220, W * 0.7)));
  const x = lin(1, ys.length, left, W - right), y = lin(domain[0], domain[1], H - bottom, top);
  const d = ys.map((v, i) => `${i ? "L" : "M"}${x(i + 1)},${y(v)}`).join("");
  return (
    <div ref={ref} className="chart-box">
      <svg className="chart" width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title}>
        <title>{title}</title>
        {niceTicks(domain[0], domain[1], 4).map((t) => (
          <g key={t}>
            <line className="gridline" x1={left} x2={W - right} y1={y(t)} y2={y(t)} />
            <text className="tick" x={left - 6} y={y(t) + 4} textAnchor="end">{format(t)}</text>
          </g>
        ))}
        {niceTicks(1, ys.length, 5).map((t) => (
          <text key={t} className="tick" x={x(t)} y={H - bottom + 15} textAnchor="middle">{t}</text>
        ))}
        <text className="axis-label" x={(left + W - right) / 2} y={H - 4} textAnchor="middle">{xLabel}</text>
        <text className="axis-label" transform={`translate(11 ${(top + H - bottom) / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
        <path d={d} fill="none" stroke="#2a78d6" strokeWidth={2} />
        {marks.map((m) => (
          <g key={m.label} {...tp(<>{m.label}</>)}>
            <circle cx={x(m.i)} cy={y(ys[m.i - 1])} r={5} fill="#2a78d6" stroke="#fff" strokeWidth={2} />
            <circle cx={x(m.i)} cy={y(ys[m.i - 1])} r={10} fill="transparent" />
          </g>
        ))}
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------- probability / score bar (4 clusters)

export function ProbBar({ proba, width = 132, label = "Scores for clusters 1 to 4" }: { proba: number[] | Record<string, number>; width?: number; label?: string }) {
  const tp = useTipProps();
  const p = Array.isArray(proba) ? proba : [1, 2, 3, 4].map((k) => proba[String(k)] ?? 0);
  const total = p.reduce((a, b) => a + b, 0) || 1;
  let acc = 0;
  return (
    <svg width={width} height={14} viewBox={`0 0 ${width} 14`} role="img" aria-label={label} tabIndex={0}
      {...tp(<>{p.map((v, i) => <div key={i}>Cluster {i + 1}: <b>{(v * 100).toFixed(0)}%</b></div>)}</>)}>
      {p.map((v, i) => {
        const w = (v / total) * width;
        const x0 = acc;
        acc += w;
        return <rect key={i} x={x0} y={2} width={Math.max(0, w - (i < 3 ? 2 : 0))} height={10} fill={CLUSTER_COLOR[i + 1]} rx={1.5} />;
      })}
    </svg>
  );
}

export function ConfusionMatrix({ cm, title }: { cm: number[][]; title: string }) {
  const max = Math.max(1, ...cm.flat());
  return (
    <Heatmap title={title} rows={["True C1", "True C2", "True C3", "True C4"]} cols={["Pred C1", "Pred C2", "Pred C3", "Pred C4"]}
      values={cm} color={(v) => seq(v / max)} format={(v) => String(v)} cell={[60, 36]} rowLabelWidth={64}
      tip={(r, c, v) => <>True cluster {r + 1}, predicted {c + 1}: <b>{v}</b> trials</>} />
  );
}
