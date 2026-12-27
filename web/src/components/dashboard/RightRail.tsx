import { AnimatePresence, motion } from "motion/react"
import { AlertTriangle, CheckCircle2, Cpu, Inbox, Loader2, ShieldCheck, XCircle } from "lucide-react"
import { Badge, Card, CardContent, CardDescription, CardHeader, CardTitle, ScrollArea } from "@/components/ui/primitives"
import { cn, num } from "@/lib/utils"
import { PLAN_LABELS, useWorkspace } from "@/state/workspace"

const tone = { ok: "text-ok bg-ok/10", warn: "text-warn bg-warn/10", bad: "text-bad bg-bad/10", default: "text-primary bg-accent" }

export function ValidatorCard({ compact = false }: { compact?: boolean }) {
  const { validation, validating, plan, planKey } = useWorkspace()
  return (
    <Card className="glass border-white/40">
      <CardHeader>
        <div>
          <CardTitle className="flex items-center gap-2"><ShieldCheck className="h-4 w-4 text-primary" />Validator</CardTitle>
          <CardDescription>Deterministic gate: ids exist, shelters open and big enough, routes connect.</CardDescription>
        </div>
        {validating ? <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" /> : validation ? <Badge variant={validation.ok ? "ok" : "bad"}>{validation.ok ? "passed" : "rejected"}</Badge> : null}
      </CardHeader>
      <CardContent>
        {!plan ? <p className="text-xs text-muted-foreground">No plan for “{PLAN_LABELS[planKey] ?? planKey}” on this run (the model's answer did not parse).</p> : !validation ? <div className="h-10 animate-pulse rounded-lg bg-muted" /> : (
          <ScrollArea className={cn(compact ? "max-h-40" : "max-h-72")}>
            <ul className="space-y-1.5 pr-2">
              {validation.issues.length === 0 && <li className="flex items-center gap-2 text-xs text-ok"><CheckCircle2 className="h-3.5 w-3.5" /> {validation.n_actions} actions, no issues</li>}
              <AnimatePresence>
                {validation.issues.map((i, k) => (
                  <motion.li key={i.path + i.code + k} initial={{ opacity: 0, x: 8 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: k * 0.03 }} className="rounded-lg border border-border/60 bg-white/40 p-2 text-xs dark:bg-white/5">
                    <div className="flex items-center gap-1.5">
                      {i.severity === "error" ? <XCircle className="h-3.5 w-3.5 text-bad" /> : <AlertTriangle className="h-3.5 w-3.5 text-warn" />}
                      <span className="font-mono text-[11px] font-medium">{i.code}</span>
                      <span className="ml-auto font-mono text-[10px] text-muted-foreground">{i.path}</span>
                    </div>
                    <p className="mt-1 text-muted-foreground">{i.message}</p>
                  </motion.li>
                ))}
              </AnimatePresence>
            </ul>
          </ScrollArea>
        )}
      </CardContent>
    </Card>
  )
}

export function SimulatorCard() {
  const { sim, simulating, simError, validation } = useWorkspace()
  return (
    <Card className="glass border-white/40">
      <CardHeader>
        <div>
          <CardTitle className="flex items-center gap-2"><Cpu className="h-4 w-4 text-primary" />Simulator</CardTitle>
          <CardDescription>Three independent structures; C is held out of training.</CardDescription>
        </div>
        {simulating && <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" />}
      </CardHeader>
      <CardContent>
        {sim ? (
          <div className="space-y-2.5">
            {(["A", "B", "C"] as const).map((v, k) => (
              <div key={v}>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="font-medium">Variant {v}{v === "C" && <Badge variant="outline" className="ml-1.5">held out</Badge>}</span>
                  <span className="font-mono">{num(sim.scores[v].robust)}</span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-muted">
                  <motion.div className="h-full rounded-full bg-primary" initial={{ width: 0 }} animate={{ width: `${Math.max(2, sim.scores[v].robust * 100)}%` }} transition={{ delay: 0.1 * k, duration: 0.8, ease: "easeOut" }} />
                </div>
                <div className="mt-1 flex justify-between text-[10px] text-muted-foreground"><span>≈{Math.round(sim.scores[v].casualties)} casualties</span><span>worst {num(sim.scores[v].worst)}</span></div>
              </div>
            ))}
            <div className="flex flex-wrap gap-1 pt-1">{sim.single_run.flags.map((f) => <Badge key={f} variant={f === "safe" ? "ok" : "warn"}>{f}</Badge>)}</div>
          </div>
        ) : simulating ? <div className="space-y-2">{[0, 1, 2].map((i) => <div key={i} className="h-8 animate-pulse rounded-lg bg-muted" />)}</div> : <p className="text-xs text-muted-foreground">{simError ?? (validation && !validation.ok ? "Blocked by the validator." : "Select a plan to simulate.")}</p>}
      </CardContent>
    </Card>
  )
}

export function FeedCard() {
  const { events } = useWorkspace()
  return (
    <Card className="glass border-white/40">
      <CardHeader>
        <div>
          <CardTitle className="flex items-center gap-2"><Inbox className="h-4 w-4 text-primary" />Incoming &amp; activity</CardTitle>
          <CardDescription>Reports, changes and system steps, newest first.</CardDescription>
        </div>
        <span className="relative mt-1 flex h-2.5 w-2.5"><span className="absolute inline-flex h-full w-full animate-pulseRing rounded-full bg-ok/60" /><span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-ok" /></span>
      </CardHeader>
      <CardContent>
        <ScrollArea className="h-56">
          <ul className="space-y-1.5 pr-2">
            <AnimatePresence initial={false}>
              {events.map((e) => (
                <motion.li key={e.id} layout initial={{ opacity: 0, y: -10, scale: 0.97 }} animate={{ opacity: 1, y: 0, scale: 1 }} transition={{ type: "spring", stiffness: 380, damping: 30 }} className="flex gap-2 rounded-lg border border-border/50 bg-white/40 p-2 text-xs dark:bg-white/5">
                  <span className={cn("mt-0.5 h-5 shrink-0 rounded-md px-1.5 text-[10px] font-semibold uppercase leading-5", tone[e.tone ?? "default"])}>{e.kind.slice(0, 3)}</span>
                  <div className="min-w-0">
                    <div className="truncate font-medium">{e.title}</div>
                    {e.detail && <div className="truncate text-muted-foreground">{e.detail}</div>}
                  </div>
                  <span className="ml-auto shrink-0 font-mono text-[10px] text-muted-foreground">{e.at}</span>
                </motion.li>
              ))}
            </AnimatePresence>
          </ul>
        </ScrollArea>
      </CardContent>
    </Card>
  )
}

export default function RightRail() {
  return (
    <div className="sticky top-4 space-y-4">
      <FeedCard />
      <ValidatorCard compact />
      <SimulatorCard />
    </div>
  )
}
