// Colour assignments. Hue is only used for data: cluster identity, magnitude or status.

export const CLUSTERS = [1, 2, 3, 4] as const;
export type Cluster = (typeof CLUSTERS)[number];

// Validated categorical set (CVD-checked all-pairs); every cluster also has its own marker shape.
export const CLUSTER_COLOR: Record<number, string> = { 1: "#2a78d6", 2: "#eda100", 3: "#1baf7a", 4: "#e34948" };
export const CLUSTER_TEXT: Record<number, string> = { 1: "#ffffff", 2: "#15222c", 3: "#ffffff", 4: "#ffffff" };
export const CLUSTER_SHAPE: Record<number, "circle" | "square" | "triangle" | "diamond"> = {
  1: "circle",
  2: "square",
  3: "triangle",
  4: "diamond",
};

export const SCHEME_COLOR: Record<string, string> = { loso: "#2a78d6", lco: "#eb6834", skf: "#1baf7a" };
export const SCHEME_SHAPE: Record<string, "circle" | "square" | "triangle"> = { loso: "circle", lco: "square", skf: "triangle" };
export const SCHEME_LABEL: Record<string, string> = {
  loso: "New listener (leave-one-subject-out)",
  lco: "New sounds (leave-clips-out)",
  skf: "Seen listeners and sounds (stratified 10-fold)",
};
export const SCHEME_SHORT: Record<string, string> = { loso: "Leave-one-subject-out", lco: "Leave-clips-out", skf: "Stratified 10-fold" };

export const INK = "#15222c";
export const INK2 = "#47555f";
export const MUTED = "#6b7781";
export const GRID = "#e4ebea";

type RGB = [number, number, number];
const hex = (h: string): RGB => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)) as RGB;
const toHex = (c: RGB) => "#" + c.map((v) => Math.round(v).toString(16).padStart(2, "0")).join("");
const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

function ramp(stops: string[]) {
  const s = stops.map(hex);
  return (t: number) => {
    const x = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0)) * (s.length - 1);
    const i = Math.min(Math.floor(x), s.length - 2);
    return toHex(mix(s[i], s[i + 1], x - i));
  };
}

// Sequential (single hue, light -> dark) for magnitudes
export const seq = ramp(["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]);
// Diverging blue <-> neutral grey <-> red for signed values, t in [-1, 1]
const divNeg = ramp(["#eeefec", "#b7d3f6", "#6da7ec", "#256abf", "#104281"]);
const divPos = ramp(["#eeefec", "#f6c3c2", "#ec8a89", "#e34948", "#9e2a2a"]);
export const div = (t: number) => (t < 0 ? divNeg(Math.min(1, -t)) : divPos(Math.min(1, t)));

export function textOn(bg: string): string {
  const [r, g, b] = hex(bg).map((v) => {
    const c = v / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  const L = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  return L > 0.4 ? INK : "#ffffff";
}

export const pct = (v: number | null | undefined, d = 1) => (v == null || !Number.isFinite(v) ? "–" : `${(v * 100).toFixed(d)}%`);
export const fmt = (v: number | null | undefined, d = 2) => (v == null || !Number.isFinite(v) ? "–" : v.toFixed(d));
