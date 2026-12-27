import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Link, useSearchParams } from "react-router-dom"
import { AnimatePresence, motion } from "motion/react"
import { Compass, Pause, Play, RotateCcw } from "lucide-react"
import { api, type Run, type World } from "@/lib/api"
import { couple, readable, Scene, tickAt, type Pad } from "./scene"
import { roadNow } from "./traffic"
import type { Candidate, Council, Geo, LiveSim } from "./types"
import "./live.css"

type Act = "alone" | "council" | "split" | "break"
const ACTS: { id: Act; label: string }[] = [
  { id: "alone", label: "The model alone" }, { id: "council", label: "Many futures" }, { id: "split", label: "Two outcomes" }, { id: "break", label: "Break it" },
]
const EASE = [0.16, 1, 0.3, 1] as const
const n0 = (x: number) => Math.round(x).toLocaleString("en-US")
const AUTHOR: Record<Candidate["author"], string> = { model: "Fine-tuned model", rules: "Rule planner", optimiser: "Optimiser", search: "Simulator search" }
const nice = (r: Run) => r.family.replace("real:", "").replace(/_(us|in|gr|pt)$/, "").replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())
const PER_SEC = 18, PER_SEC_AIR = 5, PER_SEC_MOVE = 3 // simulated minutes per second; slower while people move, so they can be seen
const pads = (a: Act, board = a === "council"): Pad => { const w = innerWidth; return w < 900 ? {} : a === "split" ? { top: 290 } : { left: Math.min(470, Math.round(w * 0.32)), right: board ? 352 : 24 } }

async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
  if (!r.ok) throw new Error((await r.text()).slice(0, 240))
  return r.json()
}
async function get<T>(path: string): Promise<T> {
  const r = await fetch(path)
  if (!r.ok) throw new Error((await r.text()).slice(0, 240))
  return r.json()
}
const evacs = (s: LiveSim) => new Set([...s.cohorts, ...(s.airlifts ?? [])].map((c) => c.zone)).size
const mean = (c: Candidate | undefined) => (c?.casualties ? (c.casualties.A + c.casualties.B) / 2 : null)

export default function Live() {
  const [params, setParams] = useSearchParams()
  const [runs, setRuns] = useState<Run[]>([])
  const run = runs.find((r) => r.id === params.get("run")) ?? runs[0] ?? null
  const [world, setWorld] = useState<World | null>(null)
  const [geo, setGeo] = useState<Geo | null>(null)
  const [council, setCouncil] = useState<Council | null>(null)
  const [first, setFirst] = useState<Council | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [act, setAct] = useState<Act>("alone")
  const [ready, setReady] = useState(false)
  const [splitReady, setSplitReady] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [t, setT] = useState(0)
  const [seen, setSeen] = useState(0)
  const [verdict, setVerdict] = useState(false)
  const [busy, setBusy] = useState(false)
  const [picking, setPicking] = useState(false)
  const [note, setNote] = useState(false)
  const [arm, setArm] = useState(0) // bumped to hand road clicks out again after an act change
  const [roadId, setRoadId] = useState<string | null>(null)
  const [riding, setRiding] = useState<{ zone: string; people: number; dep: number; arr: number } | null>(null)

  const elA = useRef<HTMLDivElement>(null), elB = useRef<HTMLDivElement>(null)
  const main = useRef<Scene | null>(null), side = useRef<Scene | null>(null)
  const tr = useRef(0), pr = useRef(false), ask = useRef(0)
  const horizon = council?.sims.winner.horizon_min ?? 480
  const seek = useCallback((x: number) => { tr.current = x; setT(x) }, [])
  const play = useCallback((p: boolean) => { pr.current = p; setPlaying(p) }, [])

  useEffect(() => {
    api.catalog().then((c) => {
      const real = c.runs.filter((r) => r.real), lead = real.findIndex((r) => r.seed === 200039)
      setRuns(lead > 0 ? [real[lead], ...real.filter((_, i) => i !== lead)] : real)
    }).catch((e) => setErr(`The Pivot API is not answering. ${e}`))
  }, [])

  /* one town: load the place, the council's decision, then build the scene */
  useEffect(() => {
    if (!run) return
    let dead = false, sc: Scene | null = null
    ask.current++
    setWorld(null); setGeo(null); setCouncil(null); setFirst(null); setReady(false); setErr(null); setAct("alone"); setVerdict(false); setSeen(0); setBusy(false); play(false); seek(0)
    const q = `family=${encodeURIComponent(run.family)}&seed=${run.seed}`
    const decide = post<Council>("/api/council", { family: run.family, seed: run.seed, blocked: [] })
    Promise.all([api.world(run.family, run.seed), get<Geo>(`/api/geo?${q}`)]).then(async ([raw, g]) => {
      if (dead || !elA.current) return
      const w = readable(raw, g)
      setWorld(w); setGeo(g)
      sc = new Scene(elA.current, g, w, { pad: pads("alone") })
      main.current = sc
      if (import.meta.env.DEV || params.has("debug")) (window as any).__live = { scene: sc, get side() { return side.current } }
      const [c] = await Promise.all([decide, sc.ready])
      if (dead) return
      sc.setOutcome(c.sims.model, "#ffb53d"); sc.frameAt(0, 0, performance.now())
      setCouncil(c); setFirst(c); setReady(true)
    }).catch((e) => { if (!dead) setErr(String(e.message ?? e)) })
    return () => { dead = true; side.current?.destroy(); side.current = null; setSplitReady(false); sc?.destroy(); if (main.current === sc) main.current = null }
  }, [run?.id]) // eslint-disable-line react-hooks/exhaustive-deps

  /* one clock for every map */
  useEffect(() => {
    let raf = 0, last = performance.now(), shown = 0
    const loop = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000); last = now
      if (pr.current) {
        tr.current = Math.min(horizon, tr.current + dt * (main.current?.rideRate(tr.current) ?? (main.current?.moving(tr.current) ? PER_SEC_MOVE : main.current?.flying(tr.current) ? PER_SEC_AIR : PER_SEC)))
        if (now - shown > 90 || tr.current >= horizon) { shown = now; setT(tr.current) }
        if (tr.current >= horizon) play(false)
      }
      const d = pr.current ? dt : 0
      main.current?.frameAt(tr.current, d, now); side.current?.frameAt(tr.current, d, now)
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [horizon, play])

  /* the council, replayed: every arc is a plan that was actually simulated */
  const convene = useCallback((c: Council, quick = false) => {
    const s = main.current; if (!s) return
    play(false); seek(0); setVerdict(false); setSeen(0)
    s.setOutcome(c.sims.winner); s.showRoutes(false); s.frameAt(0, 0, performance.now()); s.air.clearArcs()
    const xs = c.explored, cs = xs.map((e) => e.casualties), lo = Math.min(...cs), hi = [...cs].sort((a, b) => a - b)[Math.floor(cs.length * 0.8)] ?? 1
    const me = ++ask.current, start = performance.now(), DUR = quick ? 2600 : Math.min(6500, 1800 + xs.length * 38)
    let i = 0, last = start
    const step = (now: number) => {
      if (me !== ask.current || main.current !== s) return
      const u = Math.min(1, (now - start) / DUR), want = Math.round(xs.length * u * u * (3 - 2 * u))
      for (; i < want; i++) s.addFuture(xs[i], i, lo, hi)
      setSeen(want)
      const live = s.air.fadeArcs((now - last) / 1000, u < 1 ? 0.1 : 0); last = now
      s.map.triggerRepaint()
      if (u >= 1 && !live) s.air.clearArcs()
      if (now - start > DUR + 350) { s.showRoutes(true); s.drawRoutes(Math.min(1, (now - start - DUR - 350) / 1500)); setVerdict(true) }
      if (now - start < DUR + 2000 || live) requestAnimationFrame(step); else s.drawRoutes(1)
    }
    requestAnimationFrame(step)
  }, [play, seek])

  /** the viewer asks to travel with the convoy; dragging the map, Escape or the button ends it */
  const ride = useCallback((zone: string | null) => {
    const s = main.current; if (!s) return
    const c = s.startRide(zone); if (!c) return
    s.onLeaveRide = () => { setRiding(null); play(false) }
    seek(c.from); setRiding({ zone: c.zone, people: c.people, dep: c.dep, arr: c.arr }); play(true)
  }, [play, seek])
  const stopRide = useCallback(() => { const s = main.current; if (!s) return; s.leaveRide(); s.map.easeTo({ ...s.home(), duration: 1600 }) }, [])
  const closeSplit = useCallback(() => { side.current?.destroy(); side.current = null; setSplitReady(false); requestAnimationFrame(() => main.current?.map.resize()) }, [])

  const go = useCallback((next: Act) => {
    const s = main.current; if (!s || !council || !first || !geo || !world) return
    ask.current++
    s.armRoads(null); s.air.clearArcs(); s.leaveRide(); setBusy(false); setArm((n) => n + 1); s.setBlocked(council.blocked)
    if (next !== "split") closeSplit()
    let c = council
    if (next !== "break" && council.blocked.length) { c = first; setCouncil(first); s.setBlocked([]) }
    setAct(next); seek(0); setPicking(next === "break")
    if (next !== "split") requestAnimationFrame(() => { s.map.resize(); s.map.easeTo({ ...s.home(pads(next)), duration: 1600 }) })
    if (next === "alone") { s.setOutcome(c.sims.model, "#ffb53d"); s.showRoutes(true); s.drawRoutes(1); setVerdict(false); play(true) }
    if (next === "council") convene(c)
    if (next === "break") { play(false); setVerdict(false); s.setOutcome(c.sims.winner); s.showRoutes(true); s.drawRoutes(1) }
    if (next === "split") {
      play(false); s.setOutcome(c.sims.winner); s.showRoutes(true); s.drawRoutes(1)
      requestAnimationFrame(() => {
        if (!elB.current || side.current) { play(true); return }
        s.map.resize(); s.map.jumpTo(s.home(pads("split")))
        const b = new Scene(elB.current, geo, world, { labels: true, pad: pads("split") })
        side.current = b
        const un = couple(s.map, b.map)
        b.map.once("remove", un)
        b.ready.then(() => { if (side.current !== b) return; b.setOutcome(c.sims.model, "#ffb53d"); b.map.once("idle", () => { if (side.current === b) { setSplitReady(true); play(true) } }) })
      })
    }
  }, [council, first, geo, world, closeSplit, convene, play, seek])

  const block = useCallback(async (id: string) => {
    const s = main.current; if (!run || !council || !s) return
    s.armRoads(null); s.setBlocked([...council.blocked, id]); setBusy(true); setVerdict(false); play(false); seek(0)
    const me = ++ask.current
    try {
      const c = await post<Council>("/api/council", { family: run.family, seed: run.seed, blocked: [...council.blocked, id] })
      if (me !== ask.current) return
      setCouncil(c); setBusy(false); setPicking(false); convene(c, true)
      s.map.easeTo({ ...s.home(pads("break", true)), duration: 1400 })
    } catch (e) { if (me === ask.current) { s.setBlocked(council.blocked); setBusy(false); setErr(String((e as Error).message)) } }
  }, [run, council, convene, play, seek])

  /* roads: closing one while picking, otherwise a click opens its traffic */
  useEffect(() => {
    const s = main.current; if (!s || !ready || !council || !world) return
    const closing = act === "break" && picking && !busy, open = !closing && !busy && !riding && (act === "council" || act === "break") && verdict
    s.roadText = (id) => { const r = roadNow(world, council.sims.winner, id, tr.current), nm = world.roads.find((x) => x.id === id)?.name ?? "Unnamed road"; return r ? `${nm}: ${closing ? "close it?" : ""} ${n0(r.vph_free)} vehicles/h spare` : nm }
    s.armRoads(closing ? block : open ? setRoadId : null, closing)
    if (!open) setRoadId(null)
  }, [act, picking, busy, ready, block, council, verdict, world, arm, riding])
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "SELECT") return
      if (e.code === "Space") { e.preventDefault(); if (tr.current >= horizon) seek(0); play(!pr.current) }
      if (e.key === "Escape") stopRide()
      const i = ACTS.findIndex((a) => a.id === act)
      if (e.key === "ArrowRight" && i < 3) go(ACTS[i + 1].id)
      if (e.key === "ArrowLeft" && i > 0) go(ACTS[i - 1].id)
    }
    addEventListener("keydown", k); return () => removeEventListener("keydown", k)
  }, [act, go, horizon, play, seek, stopRide])

  const cand = (id?: string) => council?.candidates.find((c) => c.id === id)
  const winner = cand(council?.winner_id), model = cand(council?.model_id)
  const A = council ? tickAt(council.sims.model.trace, t) : null, B = council ? tickAt(council.sims.winner.trace, t) : null
  const road = (id: string) => world?.roads.find((r) => r.id === id)?.name ?? `road ${id}`
  const threatened = world?.zones.filter((z) => z.eta != null && z.eta < horizon) ?? []
  const idle = council ? evacs(council.sims.model) === 0 : false
  const same = !!council && council.winner_id === council.model_id
  const best = useMemo(() => { if (!council) return []; let b = Infinity; return council.explored.map((e) => (b = Math.min(b, e.casualties))) }, [council])
  const moves = (() => {
    if (!council || !winner) return ""
    const s = council.sims.winner, ppl = s.cohorts.reduce((a, c) => a + c.people, 0), air = new Set((s.airlifts ?? []).map((a) => a.zone)).size
    const eta = (id: string) => threatened.find((z) => z.id === id)?.eta ?? 1e9, inPath = (id: string) => eta(id) < horizon
    const zones = [...new Set(s.cohorts.map((c) => c.zone))], hot = zones.filter(inPath).sort((a, b) => eta(a) - eta(b)), spare = zones.length - hot.length
    const lead = world?.zones.find((z) => z.id === hot[0])
    const areas = (n: number) => `${n} ${n === 1 ? "area" : "areas"}`
    const parts = []
    if (zones.length) parts.push(`Moves ${n0(ppl)} people out of ${areas(zones.length)}${lead ? `, ${lead.name} first in the fire's path` : ""}.${spare ? ` ${spare === zones.length ? "All" : spare} of them leave as a precaution.` : ""}`)
    if (air) parts.push(`Flies people out of ${air} ${air === 1 ? "area" : "areas"} by helicopter, the most vulnerable first.`)
    if (!parts.length) parts.push("Holds people in place and sends crews to slow the fire: the safest option the planners could find.")
    if (!same && act === "council") parts.push(idle ? "The model left them all in place." : "The model's own plan loses more lives.")
    if (same) parts.push("No other plan saves at least 1% more, so the model's plan stays.")
    return parts.join(" ")
  })()
  const rideZone = (() => { // the area most in danger whose whole route follows mapped streets
    const cs = [...(council?.sims.winner.cohorts ?? [])].filter((c) => c.legs.length), eta = (id: string) => threatened.find((z) => z.id === id)?.eta ?? 1e9
    const ok = cs.filter((c) => c.legs.every((l) => l.road && geo?.links[l.road]?.snapped))
    return (ok.length ? ok : cs).sort((a, b) => eta(a.zone) - eta(b.zone) || b.people - a.people)[0]?.zone ?? null
  })()
  const ended = t >= horizon - 1

  const say = !council ? null
    : act === "alone" ? { h: idle ? <>It sent a warning.<br /><em>It moved no one.</em></> : <>The model's plan,<br /><em>on its own.</em></>, p: `${threatened.length} ${threatened.length === 1 ? "area is" : "areas are"} in the fire's path. ${council.model_source === "fail-closed" ? "Every plan the model wrote failed the validator, so the system fell back to warnings only." : idle ? "The fine-tuned model chose to issue an alert and nothing else." : `The fine-tuned model evacuates ${evacs(council.sims.model)}.`}` }
    : act === "council" || (act === "break" && !picking && !busy) ? (verdict
      ? { h: same ? <>The model's plan<br /><em>survives every challenge.</em></> : <>{act === "break" ? "It found" : "One future"}<br /><em>{act === "break" ? "another way." : "holds."}</em></>, p: moves }
      : { h: <>Try every future.<br /><em>Keep the one that saves the most.</em></>, p: act === "break" ? `${road(council.blocked[council.blocked.length - 1])} is closed. The planners start again.` : "The model, the rule planners, the optimiser and the search each propose. The simulator burns every plan and counts." })
    : act === "break" ? (busy ? { h: <>Road closed.<br /><em>Thinking again.</em></>, p: "Every plan is being tested on the new map, now." } : { h: <>Close a road.<br /><em>Any road.</em></>, p: council.blocked.length ? `${council.blocked.map(road).join(", ")} ${council.blocked.length > 1 ? "are" : "is"} still closed. Click another one on the map.` : "Click one on the map. Pivot has to find another way out." })
    : null

  return (
    <div className={`lv act-${act}`}>
      <div className="lv-stage">
        <div className="lv-map lv-b" ref={elB} hidden={act !== "split"} />
        <div className="lv-map lv-a" ref={elA} />
      </div>
      <div className="lv-shade" aria-hidden="true" />

      <header className="lv-top">
        <Link to="/" className="lv-brand"><img src="/logo.png" alt="" /><b>Pivot</b></Link>
        <select aria-label="Town" value={run?.id ?? ""} onChange={(e) => setParams({ run: e.target.value })}>
          {runs.map((r) => <option key={r.id} value={r.id}>{nice(r)}, fire {r.id.replace(/\D+/g, "")}</option>)}
        </select>
        <nav aria-label="Acts">{ACTS.map((a) => <button key={a.id} disabled={!ready} aria-current={act === a.id} onClick={() => go(a.id)}>{a.label}</button>)}</nav>
        <div className="lv-tools">
          {world?.weather.wind_speed_ms != null && <span className="lv-wind"><i style={{ transform: `rotate(${(world.weather.wind_dir_deg ?? 0) + 180}deg)` }}>↑</i>{world.weather.wind_speed_ms} m/s</span>}
          <button aria-label="Reset the view, north up" title="Reset the view, north up" onClick={() => main.current?.map.easeTo({ ...main.current.home(), duration: 900 })}><Compass /></button>
          <Link to="/dashboard/overview">Dashboard</Link>
        </div>
      </header>

      <AnimatePresence>
        {!ready && !err && <motion.div className="lv-load" exit={{ opacity: 0 }} transition={{ duration: 0.9 }}><p>{geo ? "Testing plans in the simulator" : "Raising the terrain"}</p><i /></motion.div>}
      </AnimatePresence>
      {err && <div className="lv-err" role="alert"><p>{err}</p><button onClick={() => location.reload()}>Try again</button></div>}

      {ready && council && act !== "split" && say && !riding && (
        <AnimatePresence mode="wait">
          <motion.section key={`${act}${verdict}${busy}${picking}${council.blocked.length}`} className="lv-say" initial={{ opacity: 0, y: 22 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, transition: { duration: 0.15 } }} transition={{ duration: 0.8, ease: EASE }}>
            <h1>{say.h}</h1>
            <p>{say.p}</p>
            {act === "alone" && A && <div className="lv-big bad"><b>{n0(A.casualties)}</b><span>lives lost so far<br />in this simulated fire</span></div>}
            {verdict && !same && winner && mean(winner) != null && <div className="lv-big good"><b>{n0(mean(winner)!)}</b><span>lives lost on average<br />{mean(model) != null && model?.status !== "rejected" ? `the model alone: ${n0(mean(model)!)}` : "the model's own plan can no longer run"}</span></div>}
            {act === "alone" && <button className="lv-go" onClick={() => go("council")}>Convene the council</button>}
            {act === "council" && verdict && <button className="lv-go" onClick={() => go("split")}>Run both, side by side</button>}
            {verdict && !!council.sims.winner.cohorts.length && <button className="lv-go quiet" onClick={() => ride(rideZone)}>Ride with a convoy</button>}
            {act === "break" && verdict && <button className="lv-go quiet" onClick={() => go("break")}>Close another road</button>}
          </motion.section>
        </AnimatePresence>
      )}

      {ready && council && (act === "council" || (act === "break" && !picking && !busy)) && !riding && !roadId && (
        <motion.aside className="lv-board" initial={{ opacity: 0, x: 24 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.7, ease: EASE }}>
          <div className="lv-count"><b>{n0((seen / Math.max(1, council.explored.length)) * council.sims_run)}</b><span>fires simulated<br />in {council.seconds.toFixed(1)} s</span></div>
          <Descent c={council} best={best} seen={seen} />
          <ol className={verdict ? "on" : ""}>
            {[...council.candidates].sort((a, b) => +(b.id === council.winner_id) - +(a.id === council.winner_id) || (mean(a) ?? 1e9) - (mean(b) ?? 1e9)).filter((c, i, l) => c.id === council.winner_id || c.id === council.model_id || i < 5 || l.length < 6).slice(0, 6).map((c) => (
              <li key={c.id} className={`${c.status} ${c.author}`}>
                <span>{c.author === "model" ? "Fine-tuned model" : c.label}{c.author === "model" && c.status !== "rejected" && council.model_source === "fail-closed" && <i>fell back to warnings only</i>}</span>
                <b>{c.status === "rejected" ? "cannot run" : mean(c) != null ? n0(mean(c)!) : ""}</b>
              </li>
            ))}
          </ol>
          {verdict && winner && <p className="lv-by">Winning plan written by: <b>{AUTHOR[winner.author].toLowerCase()}</b><br />Click a road to see its traffic.</p>}
        </motion.aside>
      )}

      {roadId && world && council && !riding && <Road world={world} sim={council.sims.winner} id={roadId} t={t} close={() => setRoadId(null)} />}
      {riding && (
        <motion.section className="lv-ride" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.7, ease: EASE }}>
          <h2>{t < riding.dep ? "Everyone out." : t < riding.arr ? "On the road." : "They made it."}</h2>
          <p>{(() => { const nm = world?.zones.find((z) => z.id === riding.zone)?.name; return t < riding.dep ? `${nm} is leaving, ${n0(riding.people)} people in all. People walk out and board.` : t < riding.arr ? `The first convoy out of ${nm}, escorted front and back.` : `The first convoy from ${nm} is walking into the shelter.` })()}</p>
          <button className="lv-go quiet" onClick={stopRide}>Back to the whole town</button>
        </motion.section>
      )}

      {act === "split" && council && A && B && (
        <>
          <Side cls="l" title="Model alone" x={A} sub={idle ? "Warned. Nobody moved." : `${evacs(council.sims.model)} areas evacuated`} />
          <Side cls="r" title="Pivot council" x={B} sub={`${evacs(council.sims.winner)} areas evacuated`} />
          {!splitReady && <div className="lv-wait">Lighting the same fire twice</div>}
          <AnimatePresence>
            {ended && splitReady && (
              <motion.div className="lv-end" initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 1, ease: EASE }}>
                {A.casualties - B.casualties >= 0.5
                  ? <><b>{n0(A.casualties) === n0(B.casualties) ? "Fewer" : n0(Math.round(A.casualties) - Math.round(B.casualties))}</b><span>more people alive</span></>
                  : B.casualties - A.casualties >= 0.5 ? <span className="even">This time the council's plan lost {n0(B.casualties - A.casualties)} more</span>
                  : <span className="even">No difference in this fire</span>}
                <p>Same town, same wind, same fire. {mean(model) != null && mean(winner) != null && model?.status !== "rejected" && `Averaged over many simulated fires: ${n0(mean(model)!)} lost with the model alone, ${n0(mean(winner)!)} with the council.`}</p>
                <button className="lv-go" onClick={() => go("break")}>Now try to break it</button>
              </motion.div>
            )}
          </AnimatePresence>
        </>
      )}

      {ready && council && (
        <footer className="lv-time">
          <button aria-label={playing ? "Pause" : "Play"} onClick={() => { if (t >= horizon) seek(0); play(!playing) }}>{playing ? <Pause /> : <Play />}</button>
          <button aria-label="Restart" onClick={() => { seek(0); play(true) }}><RotateCcw /></button>
          <time>{Math.floor(t / 60)}h {String(Math.floor(t % 60)).padStart(2, "0")}m</time>
          {(act === "council" || act === "break") && B && t > 0 && <span className="lv-flow"><b>{n0(B.moving)}</b> on the way <b>{n0(B.safe)}</b> in shelter</span>}
          <div className="lv-track">
            {threatened.map((z) => { const e = council.sims.winner.fire_eta_min[z.id]; return e == null || e > horizon ? null : <i key={z.id} style={{ left: `${(e / horizon) * 100}%` }} title={`Fire reaches ${z.name}`} /> })}
            <input type="range" min={0} max={horizon} step={1} value={t} aria-label="Simulated time" onChange={(e) => { play(false); seek(+e.target.value) }} style={{ ["--p" as string]: `${(t / horizon) * 100}%` }} />
          </div>
          <button className="lv-info" aria-expanded={note} onClick={() => setNote((x) => !x)}>What is real here</button>
        </footer>
      )}
      {geo && <p className="lv-credit">{geo.imagery.attribution}</p>}
      <AnimatePresence>
        {note && geo && council && (
          <motion.div className="lv-note" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
            <dl>
              <dt>Real</dt><dd>Terrain, imagery, streets, building positions, the weather of a past day.</dd>
              <dt>Simulated</dt><dd>The fire, everyone's movement and every number. The simulator compares plans. It does not predict a real fire.</dd>
              <dt>Illustrated</dt><dd>Single people, cars, buses and escort cars. The simulator moves groups of people: when they leave, by which roads and when they arrive. Each drawn convoy stands for more vehicles than you see. Time slows down while they move.</dd>
              <dt>Estimated</dt><dd>The fire's shape between areas, building sizes, the exact streets a convoy takes, where the fire started, and each road's capacity: set by its type on the map, plus 25 to 50% where parallel streets join the same two areas. A dashed route is a link the simulator uses where we found no mapped street. Terrain is drawn 1.35 times taller and the helicopter many times larger. Its speed, 10 seats and start-up time are our assumptions.</dd>
              <dt>Model answer</dt><dd>{council.model_source === "live-cache" ? "Generated earlier by the fine-tuned model and stored." : council.model_source === "fail-closed" ? "Rejected by the validator, replaced by warnings only." : "Stored answer from the evaluation run."} The council's answer is computed on this laptop. Opening the same fire again reuses it.</dd>
            </dl>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

/* one road's traffic, read off the simulated run */
function Road({ world, sim, id, t, close }: { world: World; sim: LiveSim; id: string; t: number; close: () => void }) {
  const r = roadNow(world, sim, id, t); if (!r) return null
  const road = world.roads.find((x) => x.id === id)!, steps = sim.traffic?.[id]?.steps ?? [], ph = sim.physics!
  const end = Math.max(60, ...steps.filter((s) => s[1] > 0.05).map((s) => s[0])) + 10, W = 300, H = 92, top = Math.max(1, ...steps.map((s) => s[3]), ...steps.map((s) => s[1])) * 1.12
  const X = (m: number) => (m / end) * W, Y = (v: number) => H - (v / top) * H, limit = steps[0]?.[3]
  const factor = road.status === "congested" ? 0.5 : road.status === "restricted" ? 0.6 : 1
  const row = (k: string, v: string) => <><dt>{k}</dt><dd>{v}</dd></>
  return (
    <aside className="lv-board lv-road" aria-label="Road traffic">
      <button className="lv-x" aria-label="Close" onClick={close}>×</button>
      <h2>{road.name ?? "Unnamed road"}</h2>
      <p>{r.km.toFixed(1)} km{factor < 1 ? `, ${road.status} now` : ""}</p>
      <div className="lv-count"><b>{n0(r.on)}</b><span>{Math.round(r.on) === 1 ? "vehicle" : "vehicles"} on it now<br />{r.gap ? `one every ${n0(r.gap)} m` : r.on > 0.5 ? "well spaced" : "road is clear"}</span></div>
      {steps.length > 0 && limit != null && (
        <svg viewBox={`0 0 ${W} ${H + 15}`} role="img" aria-label="Vehicles entering over time against the road's limit">
          {steps.map((s) => s[1] > 0.05 && <rect key={s[0]} x={X(s[0] - ph.step_min) + 0.6} width={Math.max(1, X(ph.step_min) - 1.2)} y={Y(s[1])} height={H - Y(s[1])} className={s[1] / s[3] > 0.9 ? "full" : ""} />)}
          <line x1={0} x2={W} y1={Y(limit)} y2={Y(limit)} /><line className="now" x1={X(Math.min(t, end))} x2={X(Math.min(t, end))} y1={0} y2={H} />
          <text x={0} y={H + 12}>0 min</text><text x={W} y={H + 12} textAnchor="end">{end} min</text><text x={W} y={Y(limit) - 4} textAnchor="end">limit</text>
        </svg>
      )}
      <dl>
        {row("Built for", `${n0(r.vph)} vehicles/h`)}
        {factor < 1 && row(`${road.status[0].toUpperCase()}${road.status.slice(1)}`, `×${factor}`)}
        {row("Everyday traffic", `${n0(r.share * 100)}% taken`)}
        {row("Spare", `${n0(r.vph_free)} vehicles/h`)}
        {row(`At ${r.ppv.toFixed(1)} people each`, `${n0(r.people_h)} people/h`)}
        {row("Drive", `${r.minutes.toFixed(1)} min at ${n0(r.kmh)} km/h`)}
        {row("Load now", `${n0(r.load * 100)}% of spare`)}
        {row("Queue now", r.waiting >= 0.5 ? `${n0(r.waiting)} vehicles` : "none")}
        {row("Busiest", r.total ? `${n0(r.peak * 100)}% at ${n0(r.peakAt)} min` : "not used")}
        {row("Through so far", `${n0(r.done)} of ${n0(r.total)} people`)}
      </dl>
      {r.from.length > 0 && <p>From {r.from.slice(0, 3).map(([z, n]) => `${world.zones.find((q) => q.id === z)?.name ?? z} (${n0(n)})`).join(", ")}.{r.clear ? ` Clear by ${n0(r.clear)} min.` : ""}</p>}
    </aside>
  )
}

function Side({ cls, title, sub, x }: { cls: string; title: string; sub: string; x: { casualties: number; safe: number; moving: number } }) {
  return (
    <section className={`lv-side ${cls}`}>
      <h2>{title}</h2><p>{sub}</p>
      <b>{n0(x.casualties)}</b><span>lives lost</span>
      <div><i>{n0(x.safe)}</i> in shelter <i>{n0(x.moving)}</i> on the way</div>
    </section>
  )
}

/* every simulated plan is a dot (lower is better); the line is the best found so far */
function Descent({ c, best, seen }: { c: Council; best: number[]; seen: number }) {
  const W = 300, H = 104, xs = c.explored
  if (!xs.length) return null
  const lo = Math.min(...best), hi = [...xs.map((e) => e.casualties)].sort((a, b) => a - b)[Math.floor(xs.length * 0.95)] || 1
  const X = (i: number) => 4 + (i / Math.max(1, xs.length - 1)) * (W - 8), Y = (v: number) => 8 + (1 - Math.min(1, (v - lo) / Math.max(1, hi - lo))) * (H - 18)
  return (
    <svg className="lv-desc" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Best plan so far falls from ${n0(best[0])} to ${n0(lo)} lives lost`}>
      {xs.slice(0, seen).map((e, i) => <circle key={i} cx={X(i)} cy={Y(e.casualties)} r={1.7} className={e.accepted ? "a" : ""} />)}
      {seen > 1 && <polyline points={best.slice(0, seen).map((v, i) => `${X(i)},${Y(v)}`).join(" ")} />}
    </svg>
  )
}
