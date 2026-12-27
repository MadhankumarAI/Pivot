import { lazy, Suspense, useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react"
import { Link } from "react-router-dom"
import { AnimatePresence, MotionConfig, motion, useInView, useMotionValueEvent, useReducedMotion, useScroll, useSpring, useTransform, type MotionValue } from "motion/react"
import { ArrowUpRight } from "lucide-react"
import "@/pages/landing/landing.css"

const ShaderBg = lazy(() => import("@/pages/landing/ShaderBg"))
const VantaBg = lazy(() => import("@/pages/landing/VantaBg"))

// Vanta settings kept outside components so the effect is not rebuilt on every render
const HALO = { baseColor: 0xff4a1a, color2: 0xff8a3d, backgroundColor: 0x0a0806, amplitudeFactor: 1.2, size: 1.9 }
const FOG = { highlightColor: 0xffd9a8, midtoneColor: 0xff9a6a, lowlightColor: 0xf3d2b8, baseColor: 0xefe6d3, blurFactor: 0.75, speed: 1.1, zoom: 0.85 }

const EASE = [0.16, 1, 0.3, 1] as const

function hasWebGL() {
  try {
    const c = document.createElement("canvas")
    return !!(c.getContext("webgl2") || c.getContext("webgl"))
  } catch {
    return false
  }
}

/* ------------------------------------------------------------------ small pieces */
function Rise({ children, delay = 0, className, y = 56 }: { children: ReactNode; delay?: number; className?: string; y?: number }) {
  return (
    <motion.div className={className} initial={{ opacity: 0, y }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, margin: "-10% 0px" }} transition={{ duration: 1, delay, ease: EASE }}>
      {children}
    </motion.div>
  )
}

function useGo<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const go = useInView(ref, { once: true, margin: "-20% 0px" })
  return [ref, go] as const
}

function Typed({ text, delay = 0, speed = 24 }: { text: string; delay?: number; speed?: number }) {
  const ref = useRef<HTMLSpanElement>(null)
  const inView = useInView(ref, { once: true, margin: "-15% 0px" })
  const reduce = useReducedMotion()
  const [n, setN] = useState(0)
  useEffect(() => {
    if (!inView || reduce) return
    let i = 0
    let iv = 0
    const t = window.setTimeout(() => {
      iv = window.setInterval(() => {
        i += 1
        setN(i)
        if (i >= text.length) window.clearInterval(iv)
      }, speed)
    }, delay)
    return () => {
      window.clearTimeout(t)
      window.clearInterval(iv)
    }
  }, [inView, reduce, text, delay, speed])
  const shown = reduce ? text.length : n
  return (
    <span ref={ref}>
      {text.slice(0, shown)}
      {shown < text.length && <i className="caret" />}
      <span style={{ opacity: 0 }}>{text.slice(shown)}</span>
    </span>
  )
}

function useCount(target: number, run: boolean, ms = 2200) {
  const [v, setV] = useState(0)
  const reduce = useReducedMotion()
  useEffect(() => {
    if (!run) return
    if (reduce) { setV(target); return }
    let raf = 0
    const t0 = performance.now()
    const tick = (t: number) => {
      const k = Math.min(1, (t - t0) / ms)
      setV(Math.round(target * (1 - Math.pow(1 - k, 4))))
      if (k < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [run, target, ms, reduce])
  return v
}

function Clock({ p }: { p: MotionValue<number> }) {
  const ref = useRef<HTMLSpanElement>(null)
  useMotionValueEvent(p, "change", (v) => {
    if (!ref.current) return
    const s = Math.round(v * 44 * 60)
    ref.current.textContent = `T+${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`
  })
  return <span ref={ref} className="hud-clock">T+00:00</span>
}

function Scene({ n, label, ghost, children }: { n: string; label: string; ghost?: boolean; children: ReactNode }) {
  const ref = useRef<HTMLElement>(null)
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start end", "end start"] })
  const y = useTransform(scrollYProgress, [0, 1], ["14%", "-14%"])
  return (
    <section ref={ref} className="scene" aria-label={label}>
      {ghost !== false && <motion.div className="ghost" style={{ y }} aria-hidden="true">{n}</motion.div>}
      <Rise className="scene-tag"><span>{n}</span><i /><span>{label}</span></Rise>
      {children}
    </section>
  )
}

function Headline({ children }: { children: ReactNode }) {
  return <Rise className="big-wrap" y={90}><h2 className="big">{children}</h2></Rise>
}

/* ------------------------------------------------------------------ scenes */
const MSGS = [
  { t: "maybe a fire near Z04, looks like it's spreading", toks: [["kind", "fire"], ["zone", "Z04"], ["confidence", "0.4"]], verdict: ["hold", "held: wants a second source"] },
  { t: "shelter at Z09 is full already", toks: [["kind", "shelter_full"], ["zone", "Z09"], ["confidence", "0.8"]], verdict: ["ok", "applied to the world"] },
]

function Observe() {
  return (
    <Scene n="01" label="Observe">
      <Headline>Listen to <em>the chaos.</em></Headline>
      <div className="cols">
        <div>
          <p className="copy">Reports arrive half-formed: a place name, a hunch, a rumour. Pivot turns each one into a claim with a confidence, and holds anything doubtful until a second source agrees.</p>
          <p className="note">Illustrative reports. The same extractor runs in the dashboard's Incoming page.</p>
        </div>
        <div className="wire">
          {MSGS.map((m, i) => (
            <div key={m.t}>
              <p className="say"><Typed text={m.t} delay={400 + i * 3200} /></p>
              <motion.div className="parse" initial={{ opacity: 0, y: 10 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, margin: "-15% 0px" }} transition={{ delay: 2 + i * 3.2, duration: 0.7, ease: EASE }}>
                {m.toks.map(([k, v]) => <span key={k} className="tok">{k}: {v}</span>)}
                <span className={`tok ${m.verdict[0]}`}>{m.verdict[1]}</span>
              </motion.div>
            </div>
          ))}
        </div>
      </div>
    </Scene>
  )
}

const CODE = [
  "{",
  '  "rationale": "fire reaches Z00 in 44 min",',
  '  "actions": [',
  '    { "type": "issue_alert", "zone_ids": ["Z00"], "level": "order" },',
  '    { "type": "evacuate_zone",',
  '      "zone_id": "Z00", "shelter_id": "S02",',
  '      "route_road_ids": ["R00", "R01"],',
  '      "start_min": 0 }',
  "  ]",
  "}",
]
function colour(line: string) {
  return line.split(/(\b[ZSR]\d{2}\b|\b\d+\b)/).map((p, i) => (/^[ZSR]\d{2}$/.test(p) ? <span key={i} className="id">{p}</span> : /^\d+$/.test(p) ? <span key={i} className="n">{p}</span> : p))
}

function Propose() {
  return (
    <Scene n="02" label="Propose">
      <Headline>Draft <em>the plan.</em></Headline>
      <div className="cols">
        <div>
          <p className="copy">A fine-tuned open model, Qwen3-8B with a LoRA adapter running on one GPU, writes the plan as plain JSON. It may only use five kinds of action and only ids that exist in this world.</p>
          <div className="margin-notes">
            <p><b>01</b>Rationale first, so the reasoning is on the record.</p>
            <p><b>02</b>Closed vocabulary: alert, evacuate, road rule, deploy, open shelter.</p>
            <p><b>03</b>Zero invented ids in the tuned model's plans.</p>
          </div>
        </div>
        <pre className="code" aria-label="Illustrative plan JSON">
          {CODE.map((l, i) => (
            <motion.span key={i} style={{ display: "block" }} initial={{ opacity: 0, x: -18 }} whileInView={{ opacity: 1, x: 0 }} viewport={{ once: true, margin: "-10% 0px" }} transition={{ delay: i * 0.12, duration: 0.6, ease: EASE }}>
              {colour(l)}
            </motion.span>
          ))}
        </pre>
      </div>
    </Scene>
  )
}

const CHECKS: { t: string; sub?: string; ok: boolean; st: string }[] = [
  { t: "ids exist in this world", ok: true, st: "pass" },
  { t: "resources are not overbooked", ok: true, st: "pass" },
  { t: "shelter S01 has room", sub: "4,200 assigned, 1,800 beds free", ok: false, st: "shelter_capacity_exceeded" },
  { t: "route connects zone to shelter", sub: "R05 does not touch Z03", ok: false, st: "route_discontinuous" },
  { t: "no contradicting actions", ok: true, st: "pass" },
]

function Verify() {
  const [ref, go] = useGo<HTMLDivElement>()
  const n = useCount(3482, go)
  return (
    <Scene n="03" label="Verify">
      <Headline>Reject what <em>can't run.</em></Headline>
      <div className="cols" ref={ref}>
        <div>
          <div className="num" aria-label="3,482 of 3,482">{n.toLocaleString("en-US")}<small>of 3,482</small></div>
          <p className="copy" style={{ marginTop: "1.4rem" }}>injected faults caught by the validator: wrong ids, overbooked resources, closed shelters, broken routes. None slipped through, and a second, separately written checker agrees on 3,000 random plans.</p>
          <p className="note">The validator is plain code with seven checks. Same input, same verdict.</p>
        </div>
        <div className={`chks ${go ? "go" : ""}`}>
          <div className="scan" />
          {CHECKS.map((c, i) => (
            <div key={c.t} className={`chk ${c.ok ? "ok" : "bad"}`} style={{ "--d": `${0.5 + i * 0.5}s` } as CSSProperties}>
              <div><b>{c.t}</b>{c.sub && <em>{c.sub}</em>}</div>
              <span className="st">{c.ok ? "✓ pass" : `✕ ${c.st}`}</span>
            </div>
          ))}
          <p className="note">Illustrative plan; the rules and codes are the real ones.</p>
        </div>
      </div>
    </Scene>
  )
}

function Simulate() {
  const [ref, go] = useGo<HTMLDivElement>()
  const METERS = [["variant A", 0.85, "0.85", false], ["variant B", 0.67, "0.67", false], ["C · held out", 0.27, "0.27", true]] as const
  return (
    <Scene n="04" label="Simulate" ghost={false}>
      <Headline>Test it against <em>the fire.</em></Headline>
      <div className="cols" ref={ref}>
        <div>
          <Rise><div className="tminus" aria-label="T plus 44 minutes">T+44<small>min</small></div></Rise>
          <p className="note">Example world: the front reaches zone Z00 in 44 minutes. Watch the map behind this page: it is the same idea, burning as you scroll.</p>
        </div>
        <div>
          <p className="copy">A deterministic simulator moves the fire, the people and the traffic. Every plan is scored under three independent structures, and one of them was never used to train or label anything.</p>
          <div className={`meters ${go ? "go" : ""}`} style={{ marginTop: "2.4rem" }}>
            {METERS.map(([l, w, v, held], i) => (
              <div key={l} className={`meter ${held ? "held" : ""}`} style={{ "--d": `${0.3 + i * 0.25}s`, "--w": w } as CSSProperties}>
                <span>{l}</span><div className="bar"><i /></div><span>{v}</span>
              </div>
            ))}
          </div>
          <p className="note">Robust score for one example plan.</p>
        </div>
      </div>
    </Scene>
  )
}

function Adapt() {
  const [i, setI] = useState(0)
  useEffect(() => {
    const t = window.setInterval(() => setI((x) => (x + 1) % 2), 2600)
    return () => window.clearInterval(t)
  }, [])
  const W = [{ w: "KEEP", cls: "keep", ev: "S01 reopens", why: "the plan still fits" }, { w: "REVISE", cls: "revise", ev: "R04 blocked", why: "the route is broken" }][i]
  return (
    <Scene n="05" label="Adapt" ghost={false}>
      <Headline>When the world moves, <em>move with it.</em></Headline>
      <div className="cols">
        <div className="flip" aria-live="polite">
          <AnimatePresence mode="wait">
            <motion.span key={W.w} className={W.cls} initial={{ y: "85%", opacity: 0 }} animate={{ y: 0, opacity: 1 }} exit={{ y: "-85%", opacity: 0 }} transition={{ duration: 0.55, ease: EASE }}>{W.w}</motion.span>
          </AnimatePresence>
        </div>
        <div>
          <div className="event">
            <AnimatePresence mode="wait">
              <motion.div key={W.ev} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -14 }} transition={{ duration: 0.4 }}>
                <b>change in the world</b>{W.ev}: {W.why}.
              </motion.div>
            </AnimatePresence>
          </div>
          <p className="copy" style={{ marginTop: "1.6rem" }}>A road closes, a shelter fills, the wind turns. Pivot decides whether the plan in force still works, and only revises when it has to. Across 20 held-out worlds it tracks the best plan at 0.29, against 0.17 for a plan that never adapts.</p>
        </div>
      </div>
    </Scene>
  )
}

const PROOF: { v: ReactNode; p: string; tag: "hit" | "miss" | "split"; l: string }[] = [
  { v: <>55<small>→</small>80<small>%</small></>, p: "of plans fully valid: first try, then with the validator able to ask for another attempt. The bar was 95%.", tag: "miss", l: "miss" },
  { v: <>84<small>%</small></>, p: "right on keep versus revise. Needless revisions are 17%, just over the 15% bar.", tag: "hit", l: "hit" },
  { v: <>0</>, p: "invented zone, road or shelter ids in the tuned model's plans.", tag: "hit", l: "hit" },
  { v: <>0.40</>, p: "tool-choice F1 against a bar of 0.80. After fixing an evaluation mismatch the model calls tools, but never declines to.", tag: "miss", l: "miss" },
  { v: <>95<small>vs</small>84<small>%</small></>, p: "Against Claude Opus on the same 80 prompts: Opus writes more valid plans (95%), Pivot's model leaves good plans alone more often (84% against 56%).", tag: "split", l: "split" },
]

function Proof() {
  return (
    <Scene n="06" label="Proof" ghost={false}>
      <Headline>Measured. <em>Misses included.</em></Headline>
      <p className="copy">Held-out worlds, thresholds fixed before the results, and a frontier model run on the same prompts. Where Pivot falls short, it says so.</p>
      <div className="proof">
        {PROOF.map((r, i) => (
          <Rise key={i} className="pr" y={36} delay={i * 0.04}>
            <div className="v">{r.v}</div>
            <p>{r.p}</p>
            <span className={`tag ${r.tag}`}>{r.l}</span>
          </Rise>
        ))}
      </div>
    </Scene>
  )
}

function Orb() {
  const x = useSpring(0, { stiffness: 220, damping: 16 })
  const y = useSpring(0, { stiffness: 220, damping: 16 })
  return (
    <Link
      to="/live"
      className="orb"
      onPointerMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect()
        x.set((e.clientX - r.left - r.width / 2) * 0.35)
        y.set((e.clientY - r.top - r.height / 2) * 0.35)
      }}
      onPointerLeave={() => { x.set(0); y.set(0) }}
    >
      <motion.span style={{ x, y, display: "grid", placeItems: "center", gap: "0.5rem" }}>
        See it<br />in 3D
        <ArrowUpRight size={22} aria-hidden="true" />
      </motion.span>
    </Link>
  )
}

function Decide() {
  return (
    <>
      <section className="paper" aria-label="A person decides">
        <Suspense fallback={null}><VantaBg kind="fog" options={FOG} className="paper-fog" /></Suspense>
        <Rise y={110}>
          <h2>A person<em>decides.</em></h2>
        </Rise>
        <div className="paper-row">
          <p>Pivot never executes anything. It shows what a plan does, what was checked and what is still uncertain, and an emergency planner makes the call. It is a research prototype: verified by a validator and a simulator that is not calibrated to real incidents.</p>
        </div>
      </section>
      <section className="halo" aria-label="Open the dashboard">
        <div className="halo-inner">
          <Rise><p className="halo-kicker">T+44:00 · the fire has passed</p></Rise>
          <Rise y={100}><h2 className="halo-title">Step <em>inside.</em></h2></Rise>
          <Rise delay={0.15}>
            <div className="halo-stage">
              <Suspense fallback={null}><VantaBg kind="halo" options={HALO} className="halo-bg" /></Suspense>
              <span className="glass-chip c1"><b>3,482</b> faults caught</span>
              <span className="glass-chip c2"><b>3</b> simulators</span>
              <span className="glass-chip c3"><b>0</b> invented ids</span>
              <Orb />
            </div>
          </Rise>
        </div>
        <div className="foot halo-foot">
          <span>Pivot · research prototype · simulator-verified, not field-validated</span>
          <nav aria-label="Footer"><Link to="/live">Live in 3D</Link><Link to="/dashboard/overview">Overview</Link><Link to="/dashboard/simulation">Simulation</Link><Link to="/dashboard/validator">Validator</Link><Link to="/dashboard/evaluation">Evaluation</Link></nav>
        </div>
      </section>
    </>
  )
}

const FACTS = ["3,482 injected faults caught", "115 held-out prompts", "20 worlds × 3 changing moments", "3 simulator structures, 1 held out", "0 invented ids", "a person decides"]

/* ------------------------------------------------------------------ page */
export default function Landing() {
  const reduce = useReducedMotion()
  const { scrollY, scrollYProgress } = useScroll()
  const mouse = useRef<[number, number]>([0.3, 0.5])
  const [gl, setGl] = useState(true)
  const wy = useTransform(scrollY, [0, 700], [0, -140])
  const wo = useTransform(scrollY, [0, 600], [1, 0.25])

  useEffect(() => {
    setGl(hasWebGL())
    const move = (e: PointerEvent) => { mouse.current = [e.clientX / window.innerWidth, e.clientY / window.innerHeight] }
    window.addEventListener("pointermove", move, { passive: true })
    const y = new URLSearchParams(window.location.search).get("y")
    if (y) window.scrollTo(0, Number(y))
    return () => window.removeEventListener("pointermove", move)
  }, [])

  return (
    <MotionConfig reducedMotion="user">
      <div className="pv">
        <div className={`pv-bg ${gl ? "" : "pv-fallback"}`} aria-hidden="true">
          {gl && <Suspense fallback={null}><ShaderBg progress={scrollYProgress} mouse={mouse} still={!!reduce} /></Suspense>}
        </div>
        <div className="pv-grain" aria-hidden="true" />

        <a className="hud-brand" href="#top" aria-label="Pivot, back to top"><img src="/logo.png" alt="Pivot" /></a>
        <Clock p={scrollYProgress} />
        <Link className="hud-link" to="/dashboard">Dashboard ↗</Link>

        <main className="pv-main" id="top">
          <section className="hero">
            <div className="hero-top">
              <motion.p className="tagline" initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.9, duration: 1.2, ease: EASE }}>
                When the map changes, <em>the plan has to change with it.</em>
              </motion.p>
              <motion.p className="hero-note" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 1.4, duration: 1.2 }}>
                A fine-tuned open model drafts evacuation plans. Deterministic code rejects what cannot run. A fire simulator tests the rest. <b>A person decides.</b>
              </motion.p>
            </div>
            <motion.h1 className="wordmark" aria-label="Pivot" style={{ y: wy, opacity: wo }}>
              {"PIVOT".split("").map((c, i) => (
                <span className="mask" key={i} aria-hidden="true">
                  <motion.span className="ch" initial={{ y: "112%" }} animate={{ y: 0 }} transition={{ delay: 0.15 + i * 0.09, duration: 1.15, ease: EASE }}>{c}</motion.span>
                </span>
              ))}
            </motion.h1>
            <div>
              <div className="cue"><i />scroll to move time forward</div>
              <div className="marq" aria-hidden="true">
                <div className="marq-track">
                  {[...FACTS, ...FACTS, ...FACTS, ...FACTS].map((f, i) => <span key={i}><b>◆</b> {f}</span>)}
                </div>
              </div>
            </div>
          </section>

          <Observe />
          <Propose />
          <Verify />
          <Simulate />
          <Adapt />
          <Proof />
          <Decide />
        </main>
      </div>
    </MotionConfig>
  )
}
