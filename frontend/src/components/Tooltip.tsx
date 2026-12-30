import { createContext, ReactNode, useCallback, useContext, useState } from "react";

type Tip = { content: ReactNode; x: number; y: number } | null;
type Ctx = { show: (content: ReactNode, e: { clientX: number; clientY: number }) => void; hide: () => void };

const TooltipContext = createContext<Ctx>({ show: () => {}, hide: () => {} });

export function TooltipProvider({ children }: { children: ReactNode }) {
  const [tip, setTip] = useState<Tip>(null);
  const show = useCallback((content: ReactNode, e: { clientX: number; clientY: number }) => {
    setTip({ content, x: e.clientX, y: e.clientY });
  }, []);
  const hide = useCallback(() => setTip(null), []);
  const w = typeof window !== "undefined" ? window.innerWidth : 1200;
  return (
    <TooltipContext.Provider value={{ show, hide }}>
      {children}
      {tip && (
        <div
          className="tooltip"
          role="status"
          style={{ left: Math.min(tip.x + 14, w - 290), top: tip.y + 14 }}
        >
          {tip.content}
        </div>
      )}
    </TooltipContext.Provider>
  );
}

export const useTooltip = () => useContext(TooltipContext);

/** Props for an SVG element that shows a tooltip on hover / focus. */
export function useTipProps() {
  const { show, hide } = useTooltip();
  return (content: ReactNode) => ({
    onMouseMove: (e: React.MouseEvent) => show(content, e),
    onMouseLeave: hide,
    onFocus: (e: React.FocusEvent<Element>) => {
      const r = (e.target as Element).getBoundingClientRect();
      show(content, { clientX: r.right, clientY: r.top });
    },
    onBlur: hide,
  });
}
