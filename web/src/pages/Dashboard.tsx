import { lazy, Suspense, useEffect, useRef, useState, type ReactNode } from "react"
import { NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom"
import { useMotionValue } from "motion/react"
import { Flame, Home, Moon, Mountain, PanelRightClose, PanelRightOpen, Sun } from "lucide-react"
import { cn } from "@/lib/utils"
import { WorkspaceProvider, useWorkspace } from "@/state/workspace"
import RightRail from "@/components/dashboard/RightRail"
import { Evaluation, Incoming, Overview, Simulation, Validator } from "@/pages/dashboard/views"
import DataModel from "@/pages/dashboard/DataModel"
import "@/pages/dashboard/dashboard.css"

const ShaderBg = lazy(() => import("@/pages/landing/ShaderBg"))

const NAV = [
  { to: "overview", label: "Overview", n: "01" },
  { to: "simulation", label: "Simulation", n: "02" },
  { to: "validator", label: "Validator", n: "03" },
  { to: "incoming", label: "Incoming", n: "04" },
  { to: "evaluation", label: "Evaluation", n: "05" },
  { to: "data-model", label: "Data & Model", n: "06" },
]

function hasWebGL() {
  try {
    const c = document.createElement("canvas")
    return !!(c.getContext("webgl2") || c.getContext("webgl"))
  } catch {
    return false
  }
}

function usePref(key: string, initial: boolean) {
  const [v, setV] = useState(() => {
    try { const s = localStorage.getItem(key); return s == null ? initial : s === "1" } catch { return initial }
  })
  const set = (x: boolean | ((p: boolean) => boolean)) => setV((p) => {
    const n = typeof x === "function" ? x(p) : x
    try { localStorage.setItem(key, n ? "1" : "0") } catch { /* storage unavailable: keep in memory */ }
    return n
  })
  return [v, set] as const
}

function Shell() {
  const { runs, run, setRun, error, validation, validating, sim, simulating, t, model } = useWorkspace()
  const [rail, setRail] = usePref("pvd.rail", false)
  const [ink, setInk] = usePref("pvd.ink", true)
  const [atmos, setAtmos] = usePref("pvd.atmos", false)
  const [gl] = useState(hasWebGL)
  const progress = useMotionValue(0)
  const mouse = useRef<[number, number]>([0.6, 0.4])
  const horizon = sim?.horizon_min ?? 480
  const onSim = useLocation().pathname.endsWith("/simulation")

  useEffect(() => { progress.set(Math.min(1, t / horizon)) }, [t, horizon, progress])
  useEffect(() => {
    const move = (e: PointerEvent) => { mouse.current = [e.clientX / window.innerWidth, e.clientY / window.innerHeight] }
    window.addEventListener("pointermove", move, { passive: true })
    return () => window.removeEventListener("pointermove", move)
  }, [])

  const led = (state: "ok" | "bad" | "busy" | "idle", label: string) => <span className={cn("pvd-led", state !== "idle" && state)}><i />{label}</span>
  const valState = validating ? "busy" : validation ? (validation.ok ? "ok" : "bad") : "idle"
  const simState = simulating ? "busy" : sim ? "ok" : "idle"

  return (
    <div className={cn("pvd", ink && "dark")}>
      {atmos && ink && (gl ? <div className="pvd-bg" aria-hidden="true"><ShaderLazy progress={progress} mouse={mouse} /></div> : <div className="pvd-bg pvd-bg-css" aria-hidden="true" />)}
      <div className="pvd-veil" aria-hidden="true" />
      <div className="pvd-grain" aria-hidden="true" />

      <div className="pvd-frame">
        <aside className="pvd-nav">
          <NavLink to="/" className="pvd-brand" aria-label="Pivot, back to the site">
            <img src="/logo.png" alt="" />
            <span><b>Pivot</b><small>command room</small></span>
          </NavLink>
          <nav className="pvd-links" aria-label="Dashboard">
            {NAV.map((n) => (
              <NavLink key={n.to} to={`/dashboard/${n.to}`} className={({ isActive }) => cn("pvd-link", isActive && "on")}>
                {({ isActive }) => (<>{isActive && <span className="bar" />}<small>{n.n}</small>{n.label}</>)}
              </NavLink>
            ))}
          </nav>
          <div style={{ flex: 1 }} />
          <div className="pvd-foot">
            <NavLink to="/live"><Mountain />Live in 3D</NavLink>
            <button onClick={() => setInk((x) => !x)}>{ink ? <Sun /> : <Moon />}{ink ? "Paper theme" : "Ink theme"}</button>
            <button onClick={() => setAtmos((x) => !x)} aria-pressed={atmos}><Flame />Atmosphere {atmos ? "on" : "off"}</button>
            <NavLink to="/"><Home />Back to site</NavLink>
          </div>
        </aside>

        <div style={{ minWidth: 0 }}>
          <header className="pvd-top">
            <label className="pvd-field">
              <span>Run</span>
              <select className="pvd-select" value={run?.id ?? ""} onChange={(e) => { const r = runs.find((x) => x.id === e.target.value); if (r) setRun(r) }}>
                {runs.map((r) => <option key={r.id} value={r.id}>{r.family.replace("real:", "").replace(/_/g, " ")} · {r.tier ?? "n/a"} · {r.id.replace("plan-test-", "#")}</option>)}
              </select>
            </label>
            <div className="pvd-leds">
              {led(error ? "bad" : run ? "ok" : "busy", "api")}
              {led(valState, "validator")}
              {led(simState, "simulator")}
              {led(model?.ok ? "ok" : model?.configured ? "bad" : "idle", "model")}
              {onSim && <span className="pvd-clock" aria-label="simulation time">T+{String(Math.round(t)).padStart(3, "0")}<span style={{ opacity: 0.55 }}> / {horizon}</span></span>}
              <button className="pvd-iconbtn" onClick={() => setRail((r) => !r)} aria-label="Toggle live panel">{rail ? <PanelRightClose /> : <PanelRightOpen />}</button>
            </div>
          </header>
          {error && <div className="pvd-banner" role="alert">API error: {error}. Start the API with <code>python -m pivot.api.server</code>.</div>}
          <div className="pvd-body">
            <main className="pvd-main">
              <Routes>
                <Route index element={<Navigate to="overview" replace />} />
                <Route path="overview" element={<Page><Overview /></Page>} />
                <Route path="simulation" element={<Page><Simulation /></Page>} />
                <Route path="validator" element={<Page><Validator /></Page>} />
                <Route path="incoming" element={<Page><Incoming /></Page>} />
                <Route path="evaluation" element={<Page><Evaluation /></Page>} />
                <Route path="data-model" element={<Page><DataModel /></Page>} />
              </Routes>
            </main>
            {rail && <aside className="pvd-rail"><RightRail /></aside>}
          </div>
        </div>
      </div>
    </div>
  )
}

function ShaderLazy(props: { progress: ReturnType<typeof useMotionValue<number>>; mouse: React.MutableRefObject<[number, number]> }) {
  return <Suspense fallback={null}><ShaderBg progress={props.progress} mouse={props.mouse} still={false} /></Suspense>
}

function Page({ children }: { children: ReactNode }) {
  return <div className="pvd-page">{children}</div>
}

export default function Dashboard() {
  return (
    <WorkspaceProvider>
      <Shell />
    </WorkspaceProvider>
  )
}
