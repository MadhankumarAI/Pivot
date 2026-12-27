import { useEffect, useMemo, useRef } from "react"
import type { Sim, World } from "@/lib/api"
import { buildStory, peopleAt, type StoryEvent } from "./story"

const fmt = (n: number) => Math.round(n).toLocaleString()
const DOT: Record<StoryEvent["kind"], string> = { order: "#ffb53d", arrive: "#43ffa8", "fire-ok": "#ff8a3d", "fire-bad": "#ff4a3a", "fire-start": "#ff4a3a" }

export default function SimStory({ world, sim, t, setT, setPlaying }: {
  world: World; sim: Sim | null; t: number; setT: (t: number) => void; setPlaying: (p: boolean) => void
}) {
  const events = useMemo(() => (sim ? buildStory(world, sim) : []), [world, sim])
  const p = peopleAt(world, sim, t)
  const now = [...events].reverse().find((e) => e.t <= t)
  const next = events.find((e) => e.t > t)
  const listRef = useRef<HTMLUListElement>(null)
  const nowIdx = now ? events.indexOf(now) : -1
  useEffect(() => {
    const el = listRef.current?.children[Math.max(0, nowIdx)] as HTMLElement | undefined
    if (el && listRef.current) listRef.current.scrollTo({ top: Math.max(0, el.offsetTop - 40), behavior: "smooth" })
  }, [nowIdx])

  if (!sim) {
    return (
      <div className="pvd-story">
        <h4>What you are about to see</h4>
        <ol className="pvd-steps">
          <li><b>1</b> Pick a plan above, or press <em>Generate with live model</em> and let the AI write one.</li>
          <li><b>2</b> The plan is checked, then played against a simulated fire.</li>
          <li><b>3</b> This panel narrates what happens, in plain words, as the clock runs.</li>
        </ol>
      </div>
    )
  }

  const o = sim.single_run.outcome
  const share = (n: number) => `${Math.max(0, (n / Math.max(1, p.total)) * 100)}%`
  const bad = p.danger > 0
  const done = t >= sim.horizon_min - 0.5
  return (
    <div className="pvd-story">
      <div className={`pvd-verdict ${bad ? "bad" : "ok"}`}>
        {bad ? <><b>{fmt(p.danger)}</b> people are in the fire's path</> : <><b>No one</b> is in the fire's path right now</>}
      </div>

      <div className="pvd-people" aria-label="where everyone is">
        <div className="bar">
          <i style={{ width: share(p.safe), background: "#43ffa8" }} />
          <i style={{ width: share(p.road), background: "#ffb53d" }} />
          <i style={{ width: share(p.home), background: "rgba(239,230,211,.28)" }} />
          <i style={{ width: share(p.danger), background: "#ff4a3a" }} />
        </div>
        <ul>
          <li><span style={{ background: "#43ffa8" }} />Safe in shelter <b>{fmt(p.safe)}</b></li>
          <li><span style={{ background: "#ffb53d" }} />On the road <b>{fmt(p.road)}</b></li>
          <li><span style={{ background: "rgba(239,230,211,.4)" }} />At home, fire far <b>{fmt(p.home)}</b></li>
          <li><span style={{ background: "#ff4a3a" }} />In fire's path <b>{fmt(p.danger)}</b></li>
        </ul>
      </div>

      <div className="pvd-now">
        <small>Right now · minute {Math.round(t)}</small>
        <p>{now ? <><b>{now.title}.</b> {now.detail}.</> : "The fire is approaching. Nothing has happened yet."}</p>
        {next && <small className="nx">Next, in {Math.max(1, Math.round(next.t - t))} min: {next.title.toLowerCase()}</small>}
      </div>

      <h4>Timeline <em>(click a line to jump there)</em></h4>
      <ul className="pvd-feed" ref={listRef}>
        {events.map((e, i) => (
          <li key={i} className={e.t <= t ? (i === nowIdx ? "now" : "past") : "future"} onClick={() => { setPlaying(false); setT(e.t) }}>
            <span className="dot" style={{ background: DOT[e.kind] }} />
            <span className="tm">{Math.round(e.t)}′</span>
            <span className="tx"><b>{e.title}</b><small>{e.detail}</small></span>
          </li>
        ))}
      </ul>

      <div className={`pvd-result ${done ? "show" : ""}`}>
        <h4>Final result</h4>
        <div className="row"><span>Protected</span><b>{fmt(o.protected)} <small>of {fmt(o.total_population)}</small></b></div>
        <div className="row"><span>Lost</span><b className="hot">{fmt(o.casualties)}</b></div>
        <small>Simulator estimate for one fire.</small>
      </div>
      <div className="pvd-legend">
        <span><i className="g" />safe</span><span><i className="a" />leaving</span><span><i className="r" />fire arrived ✕</span>
      </div>
    </div>
  )
}
