import { CLUSTER_COLOR, CLUSTER_SHAPE } from "../theme";

type Shape = "circle" | "square" | "triangle" | "diamond";

/** A data marker centred on (x, y). Size = diameter in px (>= 8 for legibility). */
export function Marker({ shape, x, y, size = 9, fill, stroke = "#ffffff", strokeWidth = 1.5, ...rest }:
  { shape: Shape; x: number; y: number; size?: number; fill: string; stroke?: string; strokeWidth?: number } & React.SVGProps<SVGPathElement>) {
  const r = size / 2;
  let d: string;
  if (shape === "square") d = `M${x - r * 0.9},${y - r * 0.9}h${r * 1.8}v${r * 1.8}h${-r * 1.8}z`;
  else if (shape === "triangle") d = `M${x},${y - r * 1.15}L${x + r * 1.1},${y + r * 0.85}L${x - r * 1.1},${y + r * 0.85}z`;
  else if (shape === "diamond") d = `M${x},${y - r * 1.2}L${x + r * 1.1},${y}L${x},${y + r * 1.2}L${x - r * 1.1},${y}z`;
  else d = `M${x - r},${y}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0`;
  return <path d={d} fill={fill} stroke={stroke} strokeWidth={strokeWidth} {...rest} />;
}

export function ClusterGlyph({ k, size = 12 }: { k: number; size?: number }) {
  return (
    <svg width={size + 4} height={size + 4} viewBox={`0 0 ${size + 4} ${size + 4}`} aria-hidden="true">
      <Marker shape={CLUSTER_SHAPE[k]} x={(size + 4) / 2} y={(size + 4) / 2} size={size} fill={CLUSTER_COLOR[k]} stroke="none" />
    </svg>
  );
}

export function ClusterBadge({ k, label }: { k: number | null | undefined; label?: string }) {
  if (k == null) return <span className="muted">–</span>;
  return (
    <span className="cluster-badge">
      <ClusterGlyph k={k} />
      {label ?? `Cluster ${k}`}
    </span>
  );
}

export function ClusterLegend() {
  return (
    <div className="legend" aria-label="Cluster legend">
      {[1, 2, 3, 4].map((k) => (
        <span key={k}>
          <ClusterGlyph k={k} size={11} /> Cluster {k}
        </span>
      ))}
    </div>
  );
}

export function Status({ kind, children }: { kind: "good" | "bad" | "warn" | "info"; children: React.ReactNode }) {
  const icon =
    kind === "good" ? (
      <path d="M3 8.5l3 3 7-7" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
    ) : kind === "bad" ? (
      <path d="M4 4l8 8M12 4l-8 8" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
    ) : kind === "warn" ? (
      <>
        <path d="M8 2.5l6 11H2z" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" />
        <path d="M8 6.5v3.2M8 11.6v.2" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
      </>
    ) : (
      <>
        <circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" strokeWidth="1.8" />
        <path d="M8 7.2v4M8 4.8v.2" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
      </>
    );
  return (
    <span className={`status ${kind}`}>
      <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
        {icon}
      </svg>
      {children}
    </span>
  );
}
