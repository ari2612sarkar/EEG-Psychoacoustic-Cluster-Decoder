import { createContext, useContext } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import { useEffect } from "react";
import { ModelCard } from "./api";
import { TooltipProvider } from "./components/Tooltip";
import { useApi } from "./hooks";
import { pct } from "./theme";
import Overview from "./pages/Overview";
import DataAudit from "./pages/DataAudit";
import Exploration from "./pages/Exploration";
import Benchmark from "./pages/Benchmark";
import Train from "./pages/Train";
import Predict from "./pages/Predict";
import Trials from "./pages/Trials";
import Plan from "./pages/Plan";

const NAV = [
  { to: "/", label: "Overview", end: true },
  { to: "/data", label: "Data audit" },
  { to: "/exploration", label: "Exploration" },
  { to: "/benchmark", label: "Model benchmark" },
  { to: "/train", label: "Train a model" },
  { to: "/predict", label: "Predict" },
  { to: "/trials", label: "Trials" },
  { to: "/plan", label: "Next steps" },
];

type ModelsResp = { active: string | null; models: ModelCard[] };
const ModelsContext = createContext<{ models: ModelsResp | null; reloadModels: () => void }>({ models: null, reloadModels: () => {} });
export const useModels = () => useContext(ModelsContext);

function Brand() {
  return (
    <NavLink to="/" className="brand" aria-label="EEG Cluster Decoder, overview">
      <svg width="34" height="34" viewBox="0 0 32 32" aria-hidden="true">
        <circle cx="16" cy="17" r="12" fill="#fff" stroke="#15222c" strokeWidth="1.8" />
        <path d="M13 5.6 16 2.2l3 3.4" fill="none" stroke="#15222c" strokeWidth="1.8" strokeLinejoin="round" />
        <circle cx="11" cy="12.5" r="2.3" fill="#2a78d6" />
        <circle cx="21" cy="12.5" r="2.3" fill="#eda100" />
        <circle cx="11" cy="21.5" r="2.3" fill="#1baf7a" />
        <circle cx="21" cy="21.5" r="2.3" fill="#e34948" />
      </svg>
      <span className="brand-name">
        EEG Cluster Decoder
        <span className="brand-sub">Psychoacoustic sound clusters</span>
      </span>
    </NavLink>
  );
}

function ScrollTop() {
  const { pathname } = useLocation();
  useEffect(() => window.scrollTo(0, 0), [pathname]);
  return null;
}

export default function App() {
  const { data: models, reload: reloadModels } = useApi<ModelsResp>("/api/models");
  const active = models?.models.find((m) => m.model_id === models.active);
  return (
    <TooltipProvider>
      <ModelsContext.Provider value={{ models, reloadModels }}>
        <ScrollTop />
        <div className="shell">
          <aside className="rail">
            <Brand />
            <nav className="nav" aria-label="Sections">
              {NAV.map((n) => (
                <NavLink key={n.to} to={n.to} end={n.end}>
                  {n.label}
                </NavLink>
              ))}
            </nav>
            <div className="rail-foot">
              {active ? (
                <>
                  <span>Model used for predictions</span>
                  <strong>{active.model_name}</strong>
                  <span>{active.feature_set_label}</span>
                  <div className="big num" style={{ marginTop: 8 }}>{pct(active.evaluation.loso?.accuracy)}</div>
                  <span>correct on unseen listeners (chance 25%)</span>
                </>
              ) : (
                <span>No active model yet.</span>
              )}
            </div>
          </aside>
          <main id="main">
            <Routes>
              <Route path="/" element={<Overview />} />
              <Route path="/data" element={<DataAudit />} />
              <Route path="/exploration" element={<Exploration />} />
              <Route path="/benchmark" element={<Benchmark />} />
              <Route path="/train" element={<Train />} />
              <Route path="/predict" element={<Predict />} />
              <Route path="/trials" element={<Trials />} />
              <Route path="/plan" element={<Plan />} />
              <Route path="*" element={<div className="page"><h1>Page not found</h1><p className="lede">Use the menu to pick a section.</p></div>} />
            </Routes>
          </main>
        </div>
      </ModelsContext.Provider>
    </TooltipProvider>
  );
}
