import { useEffect, useMemo, useRef, useState } from "react"
import { animate, motion, useInView } from "motion/react"
import { ArrowUpRight, Flame, Pause, Play, RotateCcw, Send, TriangleAlert } from "lucide-react"
import { Link } from "react-router-dom"
import { Badge, Button, Card, CardContent, CardDescription, CardHeader, CardTitle, Progress, ScrollArea } from "@/components/ui/primitives"
import { api, type EpisodeData, type GenResult, type Plan, type Report } from "@/lib/api"
import { cn, num, pct, signed } from "@/lib/utils"
import { PLAN_LABELS, useWorkspace } from "@/state/workspace"
import { FeedCard, SimulatorCard, ValidatorCard } from "@/components/dashboard/RightRail"

import TacticalMap from "@/components/sim/TacticalMap"
import SimStory from "@/components/sim/SimStory"

function useScorecards() {
  const [d, setD] = useState<Record<string, any> | null>(null)
  useEffect(() => { api.scorecards().then(setD).catch(() => setD({})) }, [])
  return d
}

export function CountUp({ value, format = (x: number) => x.toFixed(0) }: { value: number; format?: (x: number) => string }) {
  const ref = useRef<HTMLSpanElement>(null)
  const inView = useInView(ref, { once: true })
  useEffect(() => {
    if (!inView || !ref.current) return
    ref.current.textContent = format(0)
    const c = animate(0, value, { duration: 1.1, ease: "easeOut", onUpdate: (v) => { if (ref.current) ref.current.textContent = format(v) } })
    return () => c.stop()
  }, [inView, value])
  return <span ref={ref}>{format(value)}</span>
}

function Stat({ label, value, format, hint, status, delay = 0 }: { label: string; value: number | null | undefined; format: (x: number) => string; hint: string; status?: "ok" | "bad" | "warn"; delay?: number }) {
  void delay
  return (
    <Card className="glass pvd-stat border-white/40">
      <div className="lab"><span>{label}</span>{status && <span className={`pvd-flag ${status}`}>{status === "ok" ? "meets bar" : status === "bad" ? "below bar" : "close"}</span>}</div>
      <div className="val">{value == null ? "–" : <CountUp value={value} format={format} />}</div>
      <div className="hint">{hint}</div>
    </Card>
  )
}

function PageHead({ title, sub, right }: { title: string; sub: string; right?: React.ReactNode }) {
  return (
    <header className="pvd-head">
      <div><h1>{title}</h1><p>{sub}</p></div>
      {right}
    </header>
  )
}

/* one control instead of a row of tabs */
function PlanSelect() {
  const { plans, planKey, setPlanKey } = useWorkspace()
  const keys = Object.keys(plans).filter((k) => !k.endsWith("_error") && plans[k])
  return (
    <label className="pvd-field">
      <span>Plan</span>
      <select className="pvd-select" value={planKey} onChange={(e) => setPlanKey(e.target.value)}>
        {keys.map((k) => <option key={k} value={k}>{PLAN_LABELS[k] ?? k}</option>)}
      </select>
    </label>
  )
}

/* the real model: ask the fine-tuned model on the GPU box for a plan, validate it, retry, fail closed */
function LiveModel() {
  const { run, model, addPlan, armAutoplay } = useWorkspace()
  const [busy, setBusy] = useState(false)
  const [res, setRes] = useState<GenResult | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { setRes(null); setErr(null) }, [run?.id])
  const go = async () => {
    if (!run) return
    setBusy(true); setErr(null)
    try {
      const r = await api.generate(run.family, run.seed, 4)
      setRes(r)
      if (r.plan) { armAutoplay(); addPlan(r.fallback ? "live_fallback" : "live_model", r.plan) }
    } catch (e) { setErr(String(e)) } finally { setBusy(false) }
  }
  const ready = !!model?.ok || !!model?.configured // a dropped connection falls back to the server-side cache
  const status = err ? err : !model?.configured ? "No model server configured. See README_LIVE_MODEL.md." : !model.ok ? "Model server unreachable: a request will replay the last live answer if one is cached." : busy ? "Greedy answer first, then validated retries. This can take a minute or two." : res ? `${res.cached ? "Replayed from an earlier live run (model unreachable) · " : ""}${res.valid ? "Valid plan" : "No valid plan in " + res.attempts.length + " tries, failed closed to alert only"} · ${res.source} · ${res.seconds}s` : `Ready · ${model.model} (${model.dtype})`
  return (
    <div className="flex max-w-[360px] flex-col items-end gap-1.5">
      <Button size="sm" disabled={!ready || busy} onClick={go}>{busy ? "Asking the model…" : "Generate with live model"}</Button>
      <span className={cn("text-right text-[10px] leading-relaxed", err ? "text-bad" : "text-muted-foreground")}>{status}</span>
      {res && (
        <details className="w-full text-[10px] text-muted-foreground">
          <summary className="cursor-pointer text-right">attempts ({res.attempts.length})</summary>
          <ul className="mt-1 space-y-0.5">
            {res.attempts.map((a, i) => (
              <li key={i} className="flex justify-between gap-3"><span>{a.kind}</span><span className={a.ok ? "text-ok" : "text-bad"}>{a.ok ? "valid" : a.codes.join(", ")}</span></li>
            ))}
          </ul>
        </details>
      )}
    </div>
  )
}

/* ============================ Overview ============================ */
export function Overview() {
  const sc = useScorecards()
  const t = sc?.tuned, ep = sc?.episodes
  const crit = (name: string) => t?.criteria?.find((c: any) => c.criterion.startsWith(name))?.result
  const rows = [
    { name: "Tuned, greedy", d: sc?.tuned }, { name: "Tuned, schema-constrained", d: sc?.tuned_con }, { name: "Tuned, validate + retry", d: sc?.tuned_bon }, { name: "Tuned, DPO (800 pairs)", d: sc?.dpo }, { name: "Base model (untuned)", d: sc?.base },
  ].filter((r) => r.d)
  return (
    <>
      <PageHead title="Overview" sub="Measured results on held-out worlds. Numbers are copied straight from the scorecards, including the ones that miss the bar." right={<Button asChild variant="glass"><Link to="/dashboard/simulation">Open simulation <ArrowUpRight /></Link></Button>} />
      <div className="grid gap-4 sm:grid-cols-3">
        <Stat label="Plans that pass the validator" value={t?.validity?.plan?.semantic_valid_rate} format={(x) => `${(x * 100).toFixed(0)}%`} hint="bar: 95% · fails mostly on shelter capacity" status={crit("plans pass full") === "PASS" ? "ok" : "bad"} />
        <Stat label="Keep / revise decisions right" value={t?.replan?.decision_accuracy} format={(x) => `${(x * 100).toFixed(0)}%`} hint="vs the simulator's verdict" status={crit("keep/revise") === "PASS" ? "ok" : "bad"} delay={0.12} />
        <Stat label="Tracking across changing moments (C)" value={ep?.C?.tracking_ratio?.value} format={(x) => num(x, 2)} hint={`never adapting: ${num(ep?.C?.stale_forever_ratio?.value, 2)}`} status="warn" delay={0.18} />
      </div>
      <div>
        <Card className="glass border-white/40">
          <CardHeader><div><CardTitle>Plan validity by decoding strategy</CardTitle><CardDescription>Share of plans that pass full validation on the held-out quick set.</CardDescription></div></CardHeader>
          <CardContent className="space-y-4">
            {rows.map((r, i) => {
              const v = r.d?.validity?.plan?.semantic_valid_rate ?? 0
              return (
                <div key={r.name}>
                  <div className="mb-1 flex justify-between text-xs"><span className="font-medium">{r.name}</span><span className="font-mono">{pct(v)} <span className="text-muted-foreground">· n={r.d?.validity?.plan?.n ?? 0}</span></span></div>
                  <Progress value={v * 100} indicatorClassName={cn(i === rows.length - 1 ? "bg-slate-400" : "bg-primary")} />
                </div>
              )
            })}
            <p className="text-xs text-muted-foreground">The untuned base model does not produce the output schema at all, so its row shows format, not strategy quality.</p>
          </CardContent>
        </Card>
      </div>
    </>
  )
}

/* ============================ Simulation ============================ */
export function Simulation() {
  const { world, sim, simulating, t, setT, playing, setPlaying, speed, setSpeed, selectedZone, setSelectedZone, run, plan, planKey, validation, plans } = useWorkspace()
  const horizon = sim?.horizon_min ?? world?.params.horizon_min ?? 480
  const burned = useMemo(() => (world ? world.zones.filter((z) => (sim ? sim.fire_eta_min[z.id] : z.eta) != null && t >= ((sim ? sim.fire_eta_min[z.id] : z.eta) as number)).length : 0), [world, sim, t])
  const evacuating = sim?.cohorts.filter((c) => t >= c.start && c.legs.length && t < c.legs[c.legs.length - 1].t1).length ?? 0
  const arrived = sim?.cohorts.filter((c) => c.legs.length && t >= c.legs[c.legs.length - 1].t1).reduce((a, c) => a + c.people, 0) ?? 0
  const zone = world?.zones.find((z) => z.id === selectedZone)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null
      if (e.code !== "Space" || !sim || (el && /INPUT|TEXTAREA|SELECT|BUTTON/.test(el.tagName))) return
      e.preventDefault()
      if (t >= horizon) setT(0)
      setPlaying(!playing)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [sim, t, horizon, playing, setT, setPlaying])
  const ticks = useMemo(() => (world ? world.zones.map((z) => (sim ? sim.fire_eta_min[z.id] : z.eta)).filter((x): x is number => x != null && x < horizon) : []), [world, sim, horizon])
  return (
    <>
      <PageHead title="Simulation" sub={run ? `${run.family} · ${run.id} · seed ${run.seed}` : "Loading…"}
        right={<div className="flex flex-wrap items-start gap-4"><LiveModel /><PlanSelect /></div>} />
      <div className="pvd-simgrid">
        <Card className="glass pvd-stage pvd-focus relative h-[clamp(480px,calc(100svh-230px),720px)] overflow-hidden border-white/40 p-0">
                {world ? <TacticalMap world={world} sim={sim} t={t} selected={selectedZone} onSelect={setSelectedZone} /> : <div className="grid h-full place-items-center text-sm text-muted-foreground">Loading world…</div>}
        <div className="pointer-events-none absolute left-4 top-4">
          <div className="glass-strong px-3 py-2 text-[11px]"><span className="text-muted-foreground">minute </span><b className="font-mono text-sm">{Math.round(t)}</b><span className="text-muted-foreground"> of {horizon}</span></div>
        </div>
        {zone && (
          <motion.div initial={{ opacity: 0, x: 16 }} animate={{ opacity: 1, x: 0 }} className="glass-strong absolute right-4 top-4 w-56 rounded-xl p-3 text-xs">
            <div className="font-semibold">{zone.name}</div>
            <div className="mt-1 space-y-0.5 text-muted-foreground"><div>{zone.pop.toLocaleString()} people ({zone.vulnerable} vulnerable)</div><div>Fire reaches: {(sim ? sim.fire_eta_min[zone.id] : zone.eta) == null ? "never within horizon" : `${Math.round((sim ? sim.fire_eta_min[zone.id] : zone.eta) as number)} min`}</div><div>Evacuation: {sim?.cohorts.find((c) => c.zone === zone.id) ? `leaves at ${Math.round(sim.cohorts.find((c) => c.zone === zone.id)!.start)} min` : "none planned"}</div></div>
          </motion.div>
        )}
        {simulating && <div className="absolute bottom-24 left-1/2 -translate-x-1/2 rounded-full bg-foreground/80 px-3 py-1 text-xs text-background">Running 3 simulator variants…</div>}
        {/* transport */}
        <div className="glass-strong absolute inset-x-4 bottom-4 flex items-center gap-3 rounded-xl px-3 py-2.5">
          <Button size="icon" variant="default" disabled={!sim} onClick={() => (t >= horizon && setT(0), setPlaying(!playing))}>{playing ? <Pause /> : <Play />}</Button>
          <Button size="icon" variant="ghost" disabled={!sim} onClick={() => { setPlaying(false); setT(0) }}><RotateCcw /></Button>
          <div className="relative flex-1">
            <input type="range" min={0} max={horizon} step={1} value={t} onChange={(e) => (setPlaying(false), setT(+e.target.value))} className="h-2 w-full cursor-pointer appearance-none rounded-full bg-muted accent-[hsl(var(--primary))]" />
            {ticks.map((x, i) => <span key={i} className="pointer-events-none absolute top-3 h-1.5 w-0.5 rounded bg-orange-500/70" style={{ left: `${(x / horizon) * 100}%` }} />)}
          </div>
          <div className="pvd-speed" role="group" aria-label="speed">{[1, 2, 4].map((x) => <button key={x} className={speed === x ? "on" : ""} onClick={() => setSpeed(x)}>{x}×</button>)}</div>
        </div>
        </Card>
        {world && <SimStory world={world} sim={sim} t={t} setT={setT} setPlaying={setPlaying} />}
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <SimulatorCard />
        <Card className="glass border-white/40">
          <CardHeader><div><CardTitle>Plan in force</CardTitle><CardDescription>{plan?.strategy_name ?? "–"}</CardDescription></div>{validation && <Badge variant={validation.ok ? "ok" : "bad"}>{validation.ok ? "validator passed" : "rejected"}</Badge>}</CardHeader>
          <CardContent>
            <p className="mb-2 text-xs text-muted-foreground">{plan?.rationale}</p>
            <ScrollArea className="h-40"><ul className="space-y-1 pr-2 text-xs">{plan?.actions.map((a) => <li key={a.action_id} className="flex gap-2 rounded-md bg-white/40 px-2 py-1 dark:bg-white/5"><span className="font-mono text-muted-foreground">t{a.start_min}</span><span className="font-medium">{a.type}</span><span className="truncate text-muted-foreground">{a.zone_id ?? a.zone_ids?.join(",") ?? a.road_id ?? a.shelter_id ?? a.target_zone_id}</span></li>)}</ul></ScrollArea>
          </CardContent>
        </Card>
      </div>
      <p className="text-xs text-muted-foreground">{sim?.note} The map is schematic: zone centres and road links are drawn without terrain or road shapes, and the burning area is interpolated between the zones' fire arrival times. Pan by dragging, zoom with the buttons or Ctrl + scroll, double-click to reset.</p>
    </>
  )
}

/* ============================ Validator ============================ */
export function Validator() {
  const { plan, world, run } = useWorkspace()
  const sc = useScorecards()
  const counts = sc?.tuned?.validity?.plan?.issue_counts as Record<string, number> | undefined
  const [custom, setCustom] = useState("")
  const [res, setRes] = useState<string | null>(null)
  useEffect(() => { if (plan) setCustom(JSON.stringify(plan, null, 2)) }, [plan])
  const check = async () => {
    if (!run) return
    try { const v = await api.validate(run.family, run.seed, JSON.parse(custom)); setRes(v.ok ? `Passed (${v.n_actions} actions)` : v.issues.map((i) => `${i.code} at ${i.path}: ${i.message}`).join("\n")) } catch (e) { setRes(String(e)) }
  }
  return (
    <>
      <PageHead title="Validator" sub="Every plan is checked against the exact world state before it can be simulated or shown as ready." right={<PlanSelect />} />
      <div className="grid gap-4 lg:grid-cols-2">
        <ValidatorCard />
        <Card className="glass border-white/40">
          <CardHeader><div><CardTitle>Try your own plan</CardTitle><CardDescription>Edit the JSON (say, send too many people to a shelter) and re-check it against this world.</CardDescription></div><Button size="sm" onClick={check}><Send />Check</Button></CardHeader>
          <CardContent>
            <textarea value={custom} onChange={(e) => setCustom(e.target.value)} spellCheck={false} className="scroll-thin h-56 w-full resize-none rounded-lg border border-border/60 bg-white/50 p-3 font-mono text-[11px] outline-none focus:ring-2 focus:ring-ring dark:bg-black/20" />
            {res && <pre className="mt-2 whitespace-pre-wrap rounded-lg bg-muted p-2 text-[11px]">{res}</pre>}
          </CardContent>
        </Card>
      </div>
      <Card className="glass border-white/40">
        <CardHeader><div><CardTitle>Why plans get rejected</CardTitle><CardDescription>Failure counts from the tuned model's 40 held-out plans.</CardDescription></div></CardHeader>
        <CardContent className="grid gap-3 sm:grid-cols-2">
          {Object.entries(counts ?? {}).map(([k, v]) => (
            <div key={k}><div className="mb-1 flex justify-between text-xs"><span className="font-mono">{k}</span><span>{v}</span></div><Progress value={(v / 40) * 100} indicatorClassName="bg-bad" /></div>
          ))}
          {world && <p className="col-span-full text-xs text-muted-foreground">This world has {world.shelters.length} shelters with total capacity {world.shelters.reduce((a, s) => a + s.capacity, 0).toLocaleString()} for {world.zones.reduce((a, z) => a + z.pop, 0).toLocaleString()} residents.</p>}
        </CardContent>
      </Card>
      {sc?.validator_audit && <ValidatorAudit a={sc.validator_audit} />}
    </>
  )
}

function ValidatorAudit({ a }: { a: any }) {
  const m = a.mutation, f = a.fuzz, s = a.vs_simulator
  const rows = Object.entries<any>(m.by_mutation)
  return (
    <Card className="glass border-white/40">
      <CardHeader><div><CardTitle>Can the validator be trusted?</CardTitle><CardDescription>Three independent checks on the validator itself, plus a test that the checks can fail. Rules still need expert review.</CardDescription></div><Badge variant={m.total_missed === 0 ? "ok" : "bad"}>{m.total_missed === 0 ? "no faults missed" : `${m.total_missed} missed`}</Badge></CardHeader>
      <CardContent className="space-y-5">
        <div className="grid gap-3 sm:grid-cols-3">
          <div className="rounded-xl border border-border/60 bg-white/40 p-4 dark:bg-white/5"><div className="text-xs text-muted-foreground">Injected faults caught</div><div className="mt-1 text-2xl font-semibold">{m.total_caught_with_right_code} / {m.total_mutants}</div><div className="text-[11px] text-muted-foreground">{rows.length} fault types; {m.control.accepted}/{m.control.valid_plans} good plans accepted</div></div>
          <div className="rounded-xl border border-border/60 bg-white/40 p-4 dark:bg-white/5"><div className="text-xs text-muted-foreground">Agreement with a separately written checker</div><div className="mt-1 text-2xl font-semibold">{((f.verdict_agreement ?? f.agreement) * 100).toFixed(2)}%</div><div className="text-[11px] text-muted-foreground">accept/reject on {f.plans_compared.toLocaleString()} random plans ({Math.round(f.share_of_plans_that_pass * 100)}% valid); error codes identical on {(f.agreement * 100).toFixed(2)}%</div></div>
          <div className="rounded-xl border border-border/60 bg-white/40 p-4 dark:bg-white/5"><div className="text-xs text-muted-foreground">Capacity rule vs the simulator</div><div className="mt-1 text-2xl font-semibold">{s.capacity.sim_overflow_when_not_flagged === 0 ? "0" : (s.capacity.sim_overflow_when_not_flagged * 100).toFixed(1) + "%"} overflow</div><div className="text-[11px] text-muted-foreground">in plans the validator passed ({s.capacity.not_flagged}); {Math.round((s.capacity.sim_overflow_when_flagged ?? 0) * 100)}% when it flagged ({s.capacity.flagged_by_validator})</div></div>
        </div>
        <div>
          <div className="mb-2 text-xs font-medium">Detection by injected fault</div>
          <div className="grid gap-x-6 gap-y-2 sm:grid-cols-2">{rows.map(([k, v]) => <div key={k}><div className="mb-1 flex justify-between text-xs"><span>{k}</span><span className="font-mono">{v.named_right_code + v.caught_by_schema}/{v.n}</span></div><Progress value={v.n ? ((v.named_right_code + v.caught_by_schema) / v.n) * 100 : 0} /></div>)}</div>
        </div>
        {a.sensitivity && <p className="text-xs text-muted-foreground">Sensitivity check: with the validator blinded to one rule at a time, the audit noticed {Object.values<any>(a.sensitivity).filter((x) => x.noticed).length} of {Object.keys(a.sensitivity).length} removals, so a pass here is not automatic.</p>}
        <p className="text-xs text-muted-foreground">Limits: the second checker has the same author and rule list, the faults are ones we thought of, and the simulator's overflow is a looser test than the validator's static sum. An emergency planner should review the rules.</p>
      </CardContent>
    </Card>
  )
}

/* ============================ Incoming ============================ */
const EXAMPLES = ["maybe a fire near {z}, looks like it's spreading", "{z} road is blocked, trees down", "the shelter at {z} is full already", "smoke visible above {z}, around 20 hectares"]
export function Incoming() {
  const { world, run, episodes, pushEvent, lastReport, setLastReport } = useWorkspace()
  const [text, setText] = useState("")
  const [busy, setBusy] = useState(false)
  const [ep, setEp] = useState<EpisodeData | null>(null)
  const [epId, setEpId] = useState<string>("")
  const z = world?.zones[2]?.name ?? "the north ridge"
  const send = async (txt = text) => {
    if (!run || !txt.trim()) return
    setBusy(true)
    try {
      const r: Report = await api.report(run.family, run.seed, txt)
      setLastReport(r)
      const g = r.claims[0]?.gate
      pushEvent({ kind: "report", title: txt.length > 48 ? txt.slice(0, 48) + "…" : txt, detail: g ? `${g.status} · impact ${(g.impact_share * 100).toFixed(0)}% of residents` : "no claim extracted", tone: g?.status === "accepted" ? "ok" : g?.status === "needs_clarification" ? "warn" : "default" })
    } finally { setBusy(false) }
  }
  useEffect(() => { if (epId) { setEp(null); api.episode(epId).then((e) => { setEp(e); e.steps.forEach((s) => pushEvent({ kind: "change", title: `Moment ${s.t}: ${s.payloads.map((p) => p.kind).join(", ")}`, detail: s.decision ? `model: ${s.decision}${s.outcome?.startsWith("fallback") ? " (failed closed)" : ""}` : undefined, tone: s.outcome?.startsWith("fallback") ? "warn" : "default" })) }) } }, [epId, pushEvent])
  return (
    <>
      <PageHead title="Incoming data" sub="Messy reports become structured claims, are gated on confidence and impact, and kept as competing hypotheses until evidence sharpens." />
      <div className="grid gap-4 lg:grid-cols-2">
        <Card className="glass border-white/40">
          <CardHeader><div><CardTitle>Field report</CardTitle><CardDescription>Plain English, typos and hedging included.</CardDescription></div></CardHeader>
          <CardContent className="space-y-3">
            <div className="flex flex-wrap gap-1.5">{EXAMPLES.map((e) => <button key={e} onClick={() => { const t2 = e.replace("{z}", z); setText(t2); send(t2) }} className="rounded-full border border-border/60 bg-white/50 px-2.5 py-1 text-[11px] transition-all hover:-translate-y-0.5 hover:bg-white dark:bg-white/5">{e.replace("{z}", z).slice(0, 38)}…</button>)}</div>
            <div className="flex gap-2"><input value={text} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === "Enter" && send()} placeholder={`e.g. maybe fire near ${z}`} className="h-10 flex-1 rounded-lg border border-border/60 bg-white/50 px-3 text-sm outline-none focus:ring-2 focus:ring-ring dark:bg-white/5" /><Button onClick={() => send()} disabled={busy}><Send />Send</Button></div>
            {lastReport && (
              <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-3">
                {lastReport.claims.map((c, i) => (
                  <div key={i} className="rounded-lg border border-border/60 bg-white/40 p-3 text-xs dark:bg-white/5">
                    <div className="flex flex-wrap items-center gap-1.5"><Badge>{c.claim.claim_type}</Badge>{c.claim.hedged && <Badge variant="warn">hedged</Badge>}{c.claim.negated && <Badge variant="outline">negated</Badge>}<Badge variant={c.gate.status === "accepted" ? "ok" : c.gate.status === "needs_clarification" ? "warn" : "default"}>{c.gate.status}</Badge></div>
                    <div className="mt-2 text-muted-foreground">place: <b className="text-foreground">{c.claim.location_candidates?.[0]?.name ?? c.claim.location_text ?? "unknown"}</b> · severity {c.claim.severity != null ? num(c.claim.severity, 2) : "–"}</div>
                    {c.gate.question && <div className="mt-1.5 rounded-md bg-warn/10 p-2 text-warn"><TriangleAlert className="mr-1 inline h-3 w-3" />{c.gate.question}</div>}
                    <ul className="mt-1.5 list-disc pl-4 text-muted-foreground">{c.gate.reasons.slice(0, 3).map((r) => <li key={r}>{r}</li>)}</ul>
                  </div>
                ))}
                <div>
                  <div className="mb-1.5 text-xs font-medium">Live hypotheses (entropy {lastReport.entropy})</div>
                  {lastReport.hypotheses.map((h) => <div key={h.id} className="mb-1.5"><div className="flex justify-between text-[11px]"><span className="font-mono">{h.label}</span><span>{pct(h.p)}</span></div><Progress value={h.p * 100} /></div>)}
                </div>
              </motion.div>
            )}
          </CardContent>
        </Card>
        <div className="space-y-4">
          <FeedCard />
          <Card className="glass border-white/40">
            <CardHeader><div><CardTitle>Changing moments</CardTitle><CardDescription>The same world followed through successive changes; the model's plan carries forward.</CardDescription></div></CardHeader>
            <CardContent>
              <div className="mb-3 flex flex-wrap gap-1.5">{episodes.map((e) => <button key={e.id} onClick={() => setEpId(e.id)} className={cn("rounded-md border px-2 py-1 font-mono text-[10px] transition-colors hover:bg-accent", epId === e.id && "border-primary bg-accent text-accent-foreground")}>{e.id.replace("ep-", "")}</button>)}</div>
              {ep ? <ol className="relative space-y-3 border-l border-border pl-4">
                {ep.steps.map((s) => (
                  <motion.li key={s.t} initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: s.t * 0.1 }} className="text-xs">
                    <span className="absolute -left-[5px] mt-1 h-2.5 w-2.5 rounded-full bg-primary" />
                    <div className="font-medium">Moment {s.t} <Badge variant={s.decision === "revise" ? "warn" : "default"}>{s.decision ?? "no answer"}</Badge>{s.outcome?.startsWith("fallback") && <Badge variant="bad" className="ml-1">failed closed</Badge>}</div>
                    <pre className="mt-1 whitespace-pre-wrap font-mono text-[10px] text-muted-foreground">{s.changes_text}</pre>
                    {s.reason && <div className="mt-0.5 text-muted-foreground">“{s.reason}”</div>}
                  </motion.li>
                ))}
              </ol> : <p className="text-xs text-muted-foreground">{epId ? "Loading…" : "Pick an episode."}</p>}
            </CardContent>
          </Card>
        </div>
      </div>
    </>
  )
}

const H_ROWS = [{ key: "cmp_tuned", label: "Tuned" }, { key: "cmp_tuned_bon", label: "Tuned + retry" }, { key: "cmp_frontier", label: "Claude Opus" }]
const H_MEASURES: { label: string; get: (c: any) => number | null; fmt: (v: number) => string }[] = [
  { label: "Plans fully valid", get: (c) => c.validity?.plan?.semantic_valid_rate ?? null, fmt: (v) => `${Math.round(v * 100)}%` },
  { label: "Gain over best baseline (held-out C)", get: (c) => c.plan?.C?.gain_over_best_baseline?.mean ?? null, fmt: (v) => (v >= 0 ? "+" : "") + v.toFixed(3) },
  { label: "Plans clearly worse than alert-only", get: (c) => c.plan?.C?.harm_rate ?? null, fmt: (v) => `${Math.round(v * 100)}%` },
  { label: "Replan keep/revise accuracy", get: (c) => c.replan?.decision_accuracy ?? null, fmt: (v) => `${Math.round(v * 100)}%` },
  { label: "Needless revisions", get: (c) => c.replan?.needless_revision_rate ?? null, fmt: (v) => `${Math.round(v * 100)}%` },
  { label: "Plan in force valid after replan", get: (c) => c.replan?.executed_valid_rate ?? null, fmt: (v) => `${Math.round(v * 100)}%` },
]

/* ============================ Evaluation ============================ */
export function Evaluation() {
  const sc = useScorecards()
  const crit: any[] = sc?.tuned?.criteria ?? []
  const ep = sc?.episodes
  return (
    <>
      <PageHead title="Evaluation" sub="Thresholds were fixed before results were seen. Pass and fail are shown as measured." />
      <Card className="glass border-white/40">
        <CardHeader><div><CardTitle>Tuned model against the pre-set bars</CardTitle><CardDescription>115 held-out prompts: 40 plans, 25 replans, 15 hedges, 15 tool choices, 20 scenarios.</CardDescription></div></CardHeader>
        <CardContent>
          <table className="w-full text-xs"><thead><tr className="text-left text-muted-foreground"><th className="pb-2 font-medium">Criterion</th><th className="pb-2 font-medium">Measured</th><th className="pb-2 font-medium">Bar</th><th className="pb-2 text-right font-medium">Result</th></tr></thead>
            <tbody>{crit.map((c, i) => <motion.tr key={i} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.03 }} className="border-t border-border/50"><td className="py-2 pr-3">{c.criterion}</td><td className="font-mono">{typeof c.value === "number" ? c.value.toFixed(3) : "–"}</td><td className="font-mono text-muted-foreground">{c.threshold}</td><td className="text-right"><Badge variant={c.result === "PASS" ? "ok" : c.result === "FAIL" ? "bad" : "outline"}>{c.result}</Badge></td></motion.tr>)}</tbody></table>
        </CardContent>
      </Card>
      {sc?.cmp_frontier && (
        <Card className="glass border-white/40">
          <CardHeader><div><CardTitle>Head to head on the same 80 rows</CardTitle><CardDescription>Plans, replans and hedges. The frontier model (Claude Opus) got the same prompt plus the JSON schema, one attempt, no validator. Small sample: read the intervals, not just the means.</CardDescription></div></CardHeader>
          <CardContent>
            <table className="w-full text-xs"><thead><tr className="text-left text-muted-foreground"><th className="pb-2 font-medium">Measure</th>{H_ROWS.map((h) => <th key={h.key} className="pb-2 font-medium">{h.label}</th>)}</tr></thead>
              <tbody>{H_MEASURES.map((m) => (
                <tr key={m.label} className="border-t border-border/50"><td className="py-2 pr-3">{m.label}</td>{H_ROWS.map((h) => { const c = sc[h.key]; const v = c ? m.get(c) : null; return <td key={h.key} className="font-mono">{v == null ? "–" : m.fmt(v)}</td> })}</tr>
              ))}</tbody></table>
            <p className="mt-3 text-xs text-muted-foreground">Reading: the generic model writes more valid, higher-scoring plans; the tuned model is better at knowing when to leave a plan alone and rarely makes things worse. Neither clearly beats the best simple baseline yet.</p>
          </CardContent>
        </Card>
      )}
      {ep && (
        <Card className="glass border-white/40">
          <CardHeader><div><CardTitle>Moment sweep</CardTitle><CardDescription>{ep.n_episodes} worlds, {ep.n_moments} successive moments, plan carried forward (closed loop).</CardDescription></div></CardHeader>
          <CardContent className="grid gap-4 sm:grid-cols-3">
            {(["A", "B", "C"] as const).map((v) => (
              <div key={v} className="rounded-xl border border-border/60 bg-white/40 p-4 dark:bg-white/5">
                <div className="text-xs text-muted-foreground">Variant {v}{v === "C" ? " (held out)" : ""}</div>
                <div className="mt-2 space-y-2 text-xs">
                  <div><div className="flex justify-between"><span>Model tracking</span><span className="font-mono">{num(ep[v].tracking_ratio.value)}</span></div><Progress value={Math.max(0, ep[v].tracking_ratio.value) * 100} /></div>
                  <div><div className="flex justify-between"><span>Never adapt</span><span className="font-mono">{num(ep[v].stale_forever_ratio.value)}</span></div><Progress value={Math.max(0, ep[v].stale_forever_ratio.value) * 100} indicatorClassName="bg-slate-400" /></div>
                </div>
              </div>
            ))}
            <p className="col-span-full text-xs text-muted-foreground">Tracking ratio = how close the plan in force is to the best plan the search can find for that exact moment (1.0 = as good). Keep/revise matched the simulator {pct(ep.decision_accuracy)} of the time; {pct(ep.missed_revision_rate)} of needed revisions were missed.</p>
          </CardContent>
        </Card>
      )}
    </>
  )
}
