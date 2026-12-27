import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { api, type Episode, type ModelStatus, type Plan, type Report, type Run, type Sim, type Validation, type World } from "@/lib/api"

export type FeedEvent = { id: number; at: string; kind: "report" | "change" | "validator" | "simulator" | "system"; title: string; detail?: string; tone?: "ok" | "warn" | "bad" | "default" }

type Ctx = {
  runs: Run[]; episodes: Episode[]
  run: Run | null; setRun: (r: Run) => void
  world: World | null
  plans: Record<string, Plan | null | string>
  planKey: string; setPlanKey: (k: string) => void
  addPlan: (key: string, plan: Plan) => void
  armAutoplay: () => void
  model: ModelStatus | null
  plan: Plan | null
  validation: Validation | null; validating: boolean
  sim: Sim | null; simulating: boolean; simError: string | null
  t: number; setT: (t: number) => void; playing: boolean; setPlaying: (p: boolean) => void
  speed: number; setSpeed: (s: number) => void
  selectedZone: string | null; setSelectedZone: (z: string | null) => void
  events: FeedEvent[]; pushEvent: (e: Omit<FeedEvent, "id" | "at">) => void
  lastReport: Report | null; setLastReport: (r: Report | null) => void
  error: string | null
}

const WS = createContext<Ctx | null>(null)
export const useWorkspace = () => {
  const c = useContext(WS)
  if (!c) throw new Error("WorkspaceProvider missing")
  return c
}

export const PLAN_LABELS: Record<string, string> = {
  model: "Tuned model", model_constrained: "Tuned model (schema-constrained)", model_best_of_n: "Tuned model (validate + retry)",
  live_model: "Live model (just generated)", live_fallback: "Live model: failed closed (alert only)",
  eta_staged: "Staged by fire arrival", nearest_shelter: "Nearest shelter, all now", alert_only: "Alert only", search_label: "Search label (oracle)",
}

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const [runs, setRuns] = useState<Run[]>([])
  const [episodes, setEpisodes] = useState<Episode[]>([])
  const [run, setRunState] = useState<Run | null>(null)
  const [world, setWorld] = useState<World | null>(null)
  const [plans, setPlans] = useState<Record<string, Plan | null | string>>({})
  const [planKey, setPlanKey] = useState("model")
  const [validation, setValidation] = useState<Validation | null>(null)
  const [validating, setValidating] = useState(false)
  const [sim, setSim] = useState<Sim | null>(null)
  const [simulating, setSimulating] = useState(false)
  const [simError, setSimError] = useState<string | null>(null)
  const [t, setT] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [selectedZone, setSelectedZone] = useState<string | null>(null)
  const [events, setEvents] = useState<FeedEvent[]>([])
  const [lastReport, setLastReport] = useState<Report | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [model, setModel] = useState<ModelStatus | null>(null)
  const idRef = useRef(1)
  const autoRef = useRef(false)
  const armAutoplay = useCallback(() => { autoRef.current = true }, [])
  const addPlan = useCallback((key: string, plan: Plan) => { setPlans((p) => ({ ...p, [key]: plan })); setPlanKey(key) }, [])

  useEffect(() => {
    let dead = false
    const poll = () => api.modelStatus().then((m) => { if (!dead) setModel(m) }).catch(() => { if (!dead) setModel({ configured: false, ok: false }) })
    poll()
    const iv = window.setInterval(poll, 20000)
    return () => { dead = true; window.clearInterval(iv) }
  }, [])

  const pushEvent = useCallback((e: Omit<FeedEvent, "id" | "at">) => {
    setEvents((ev) => [{ ...e, id: idRef.current++, at: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }) }, ...ev].slice(0, 60))
  }, [])

  useEffect(() => {
    api.catalog().then((c) => {
      setRuns(c.runs)
      setEpisodes(c.episodes)
      if (c.runs[0]) setRunState(c.runs[0])
      pushEvent({ kind: "system", title: "Connected to the Pivot API", detail: `${c.runs.length} held-out runs, ${c.episodes.length} multi-moment episodes`, tone: "ok" })
    }).catch((e) => setError(String(e)))
  }, [pushEvent])

  useEffect(() => {
    if (!run) return
    setWorld(null); setPlans({}); setSim(null); setValidation(null); setT(0); setPlaying(false); setSelectedZone(null)
    api.world(run.family, run.seed).then(setWorld).catch((e) => setError(String(e)))
    api.plans(run.family, run.seed, run.id).then((p) => {
      setPlans(p)
      // start on a plan that actually moves people: an alert-only plan makes a flat, empty simulation
      const moves = (k: string) => { const q = p[k] as Plan | null | undefined; return !!q && typeof q === "object" && q.actions.some((a) => a.type === "evacuate_zone") }
      setPlanKey(["model_best_of_n", "model", "eta_staged", "nearest_shelter", "search_label"].find(moves) ?? "eta_staged")
    }).catch((e) => setError(String(e)))
    pushEvent({ kind: "system", title: `Loaded ${run.family}`, detail: `${run.id} · tier ${run.tier ?? "–"} · seed ${run.seed}` })
  }, [run, pushEvent])

  const plan = (plans[planKey] as Plan | null | undefined) ?? null

  useEffect(() => {
    if (!run || !plan) { setValidation(null); setSim(null); return }
    let dead = false
    setValidating(true); setSim(null); setSimError(null)
    api.validate(run.family, run.seed, plan).then((v) => {
      if (dead) return
      setValidation(v); setValidating(false)
      const errs = v.issues.filter((i) => i.severity === "error").length
      pushEvent({ kind: "validator", title: v.ok ? "Validator passed" : `Validator rejected the plan (${errs} error${errs === 1 ? "" : "s"})`, detail: v.ok ? PLAN_LABELS[planKey] : v.issues.slice(0, 2).map((i) => i.code).join(", "), tone: v.ok ? "ok" : "bad" })
      if (!v.ok) { setSimError("The simulator only runs validated plans."); return }
      setSimulating(true)
      api.simulate(run.family, run.seed, plan).then((s) => {
        if (dead) return
        setSim(s); setSimulating(false); setT(0)
        if (autoRef.current) { autoRef.current = false; setPlaying(true) }
        pushEvent({ kind: "simulator", title: "Simulation complete", detail: `robust score A ${s.scores.A.robust.toFixed(2)} · B ${s.scores.B.robust.toFixed(2)} · C ${s.scores.C.robust.toFixed(2)}`, tone: "ok" })
      }).catch((e) => { if (!dead) { setSimulating(false); setSimError(String(e)) } })
    }).catch((e) => { if (!dead) { setValidating(false); setError(String(e)) } })
    return () => { dead = true }
  }, [run, plan, planKey, pushEvent])

  useEffect(() => {
    if (!playing || !sim) return
    let raf = 0, last = performance.now()
    const step = (now: number) => {
      const dt = (now - last) / 1000; last = now
      setT((x) => { const n = x + dt * 18 * speed; if (n >= sim.horizon_min) { setPlaying(false); return sim.horizon_min } return n })
      raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [playing, sim, speed])

  const value = useMemo<Ctx>(() => ({ runs, episodes, run, setRun: setRunState, world, plans, planKey, setPlanKey, addPlan, armAutoplay, model, plan, validation, validating, sim, simulating, simError, t, setT, playing, setPlaying, speed, setSpeed, selectedZone, setSelectedZone, events, pushEvent, lastReport, setLastReport, error }),
    [runs, episodes, run, world, plans, planKey, addPlan, armAutoplay, model, plan, validation, validating, sim, simulating, simError, t, playing, speed, selectedZone, events, pushEvent, lastReport, error])
  return <WS.Provider value={value}>{children}</WS.Provider>
}
