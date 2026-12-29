import { BrowserRouter, Link, Navigate, Route, Routes } from "react-router";
import { useCallback, useEffect, useRef, useState } from "react";
import { checkBackendHealth } from "./api/health";
import type { HealthResponse } from "./api/health";
import { Workspace } from "./Workspace";
import Landing from "./Landing";
import "./phase16.css";

type ViewState =
  | { kind: "checking" }
  | { kind: "online"; health: HealthResponse }
  | { kind: "offline" }
  | { kind: "unexpected" };

function AnalyserPage() {
  const [view, setView] = useState<ViewState>({ kind: "checking" });
  const requestIdRef = useRef(0);
  const runCheck = useCallback(async () => {
    const requestId = requestIdRef.current + 1;
    requestIdRef.current = requestId;
    setView({ kind: "checking" });
    const result = await checkBackendHealth();
    if (requestIdRef.current !== requestId) return;
    setView(result);
  }, []);
  useEffect(() => { void runCheck(); }, [runCheck]);
  const isChecking = view.kind === "checking";
  return (
    <main className="page">
      <header>
        <div className="brand"><span className="logo" aria-hidden="true"><i /><i /><i /></span>TRACE</div>
        <Link to="/" className="link">← Overview</Link>
        <div className="connection" aria-live="polite">
          <span className={"dot " + view.kind} />
          {isChecking ? "Checking backend…" : view.kind === "online" ?
            "Backend online · " + view.health.device.toUpperCase() :
            view.kind === "offline" ? "Backend offline" : "Unexpected API response"}
          {view.kind !== "online" && !isChecking &&
            <button className="link" onClick={() => void runCheck()}>Retry</button>}
        </div>
      </header>
      <div className="intro">
        <h1>Deepfake analysis</h1>
        <p>Check a face for signs of manipulation in a single image or video.</p>
      </div>
      <Workspace online={view.kind === "online"} refresh={runCheck} />
      <footer>
        <span>Processed locally · Uploads removed after analysis</span>
        <span>TRACE · Research prototype</span>
      </footer>
    </main>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="/analyze" element={<AnalyserPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
