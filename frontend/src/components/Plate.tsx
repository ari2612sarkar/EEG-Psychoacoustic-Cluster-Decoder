import { ReactNode } from "react";

export function Plate({ title, sub, caption, children, className = "" }:
  { title?: ReactNode; sub?: ReactNode; caption?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <figure className={`plate ${className}`} style={{ margin: 0 }}>
      {title && <div className="plate-title">{title}</div>}
      {sub && <div className="plate-sub">{sub}</div>}
      {children}
      {caption && <figcaption className="plate-caption">{caption}</figcaption>}
    </figure>
  );
}

export function Loading({ what = "Loading" }: { what?: string }) {
  return <div className="empty" role="status">{what}…</div>;
}

export function ErrorNote({ error, hint }: { error: string; hint?: string }) {
  return (
    <div className="note error" role="alert">
      {error}
      {hint && <div className="small" style={{ marginTop: 4 }}>{hint}</div>}
    </div>
  );
}
