import type { ReactNode } from "react"
import { motion } from "motion/react"

/* Data & Model: how the data was made, what the model is, and why the numbers can be trusted.
   Every number below is copied from data/mix_v2/{report.json,DATASHEET.md}, data/validation/validation_report.md,
   finetune_kit/train.py and the work log. Diagrams are drawn here (no images). */

const EASE = [0.22, 1, 0.36, 1] as const
const fmt = (n: number) => n.toLocaleString("en-US")

/* ------------------------------------------------------------------ building blocks */
function Chapter({ n, kicker, title, lead, children }: { n: string; kicker: string; title: ReactNode; lead: ReactNode; children: ReactNode }) {
  return (
    <motion.section className="dm-chapter" initial={{ opacity: 0, y: 26 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, margin: "-8% 0px" }} transition={{ duration: 0.7, ease: EASE }}>
      <header>
        <span className="dm-n">{n}</span>
        <div>
          <small>{kicker}</small>
          <h2>{title}</h2>
          <p>{lead}</p>
        </div>
      </header>
      {children}
    </motion.section>
  )
}

function Takeaway({ children }: { children: ReactNode }) {
  return <p className="dm-take"><b>In plain words</b>{children}</p>
}

function Donut({ parts, center, sub, size = 168 }: { parts: { label: string; value: number; color: string }[]; center: string; sub: string; size?: number }) {
  const total = parts.reduce((a, p) => a + p.value, 0)
  const r = 54, c = 2 * Math.PI * r
  let off = 0
  return (
    <div className="dm-donut">
      <svg viewBox="0 0 140 140" width={size} height={size} role="img" aria-label={sub}>
        <circle cx="70" cy="70" r={r} fill="none" stroke="hsl(var(--border))" strokeWidth="16" />
        {parts.map((p) => {
          const len = (p.value / total) * c
          const el = <circle key={p.label} cx="70" cy="70" r={r} fill="none" stroke={p.color} strokeWidth="16" strokeDasharray={`${Math.max(0, len - 1.5)} ${c}`} strokeDashoffset={-off} transform="rotate(-90 70 70)" />
          off += len
          return el
        })}
        <text x="70" y="68" textAnchor="middle" className="dm-dc">{center}</text>
        <text x="70" y="84" textAnchor="middle" className="dm-ds">{sub}</text>
      </svg>
      <ul>{parts.map((p) => <li key={p.label}><i style={{ background: p.color }} />{p.label}<b>{Math.round((p.value / total) * 100)}%</b></li>)}</ul>
    </div>
  )
}

function Bars({ rows, unit = "" }: { rows: { label: string; value: number; color: string; note?: string }[]; unit?: string }) {
  const max = Math.max(...rows.map((r) => r.value))
  return (
    <ul className="dm-bars">
      {rows.map((r) => (
        <li key={r.label}>
          <span>{r.label}</span>
          <div><motion.i style={{ background: r.color }} initial={{ width: 0 }} whileInView={{ width: `${(r.value / max) * 100}%` }} viewport={{ once: true }} transition={{ duration: 0.9, ease: EASE }} /></div>
          <b>{fmt(r.value)}{unit}</b>
          {r.note && <small>{r.note}</small>}
        </li>
      ))}
    </ul>
  )
}

/* ------------------------------------------------------------------ 1. the recipe */
const STEPS = [
  { t: "Make a world", s: "a town and a fire", g: "world" },
  { t: "Pick hard cases", s: "not just easy ones", g: "tiers" },
  { t: "Try many plans", s: "rules · optimiser", g: "plans" },
  { t: "Validate", s: "drop impossible", g: "check" },
  { t: "Simulate", s: "many fire variants", g: "fire" },
  { t: "Keep the best", s: "becomes the answer", g: "star" },
] as const

function Glyph({ g }: { g: (typeof STEPS)[number]["g"] }) {
  const s = { stroke: "currentColor", strokeWidth: 2, fill: "none", strokeLinecap: "square" as const }
  switch (g) {
    case "world": return <g {...s}><circle cx="-14" cy="-8" r="5" /><circle cx="14" cy="-10" r="5" /><circle cx="0" cy="12" r="6" /><path d="M-10 -8 L9 -10 M-12 -4 L-3 8 M12 -6 L4 8" /></g>
    case "tiers": return <g {...s}><path d="M-18 14 H-8 V6 H2 V-2 H12 V-12 H20" /><path d="M-18 14 H20" opacity=".4" /></g>
    case "plans": return <g {...s}><path d="M-16 -12 H8 M-16 -2 H16 M-16 8 H-2 M-16 18 H12" /></g>
    case "check": return <g {...s}><rect x="-16" y="-16" width="32" height="32" /><path d="M-8 0 L-2 7 L9 -8" /></g>
    case "fire": return <g {...s}><path d="M0 -18 C8 -6 14 0 14 8 A14 14 0 0 1 -14 8 C-14 0 -6 -4 0 -18 Z" /></g>
    case "star": return <g {...s}><path d="M0 -17 L5 -5 L18 -4 L8 5 L11 18 L0 11 L-11 18 L-8 5 L-18 -4 L-5 -5 Z" /></g>
  }
}

function Recipe() {
  const w = 160
  return (
    <svg className="dm-svg" viewBox={`0 0 ${STEPS.length * w} 150`} role="img" aria-label="how a training answer is made, in six steps">
      {STEPS.map((st, i) => (
        <g key={st.t} transform={`translate(${i * w + 8} 6)`}>
          <rect width={w - 24} height="138" fill="hsl(var(--card))" stroke="hsl(var(--border))" />
          <text x="10" y="20" className="dm-no">{String(i + 1).padStart(2, "0")}</text>
          <g transform={`translate(${(w - 24) / 2} 62)`} className="dm-glyph"><Glyph g={st.g} /></g>
          <text x={(w - 24) / 2} y="104" textAnchor="middle" className="dm-st">{st.t}</text>
          <text x={(w - 24) / 2} y="121" textAnchor="middle" className="dm-ss">{st.s}</text>
          {i < STEPS.length - 1 && <path d={`M${w - 22} 69 H${w - 2}`} className="dm-arrow" />}
        </g>
      ))}
    </svg>
  )
}

/* ------------------------------------------------------------------ 2. the worlds */
const TOWNS = [
  { n: "Shimla", p: 169993, s: "train", c: "IN" }, { n: "Mussoorie", p: 26603, s: "train", c: "IN" }, { n: "Lahaina", p: 12391, s: "train", c: "US" },
  { n: "Big Bear", p: 5040, s: "train", c: "US" }, { n: "Mati", p: 4938, s: "train", c: "GR" }, { n: "Paradise", p: 4760, s: "train", c: "US" },
  { n: "Gatlinburg", p: 3574, s: "train", c: "US" }, { n: "Pedrógão Grande", p: 1052, s: "train", c: "PT" },
  { n: "Kullu", p: 17994, s: "dev", c: "IN" },
  { n: "Almora", p: 34117, s: "test", c: "IN" }, { n: "Estes Park", p: 6024, s: "test", c: "US" },
] as const
const LANES = [
  { id: "train", label: "Train", note: "the model learns from these", color: "var(--c-train)" },
  { id: "dev", label: "Dev", note: "watch training progress", color: "var(--c-dev)" },
  { id: "test", label: "Test", note: "towns it has never seen", color: "var(--c-test)" },
] as const

function Towns() {
  const r = (p: number) => 11 + 13 * Math.log10(p / 1000 + 1)
  return (
    <div className="dm-towns">
      {LANES.map((l) => (
        <div key={l.id} className="dm-lane" style={{ ["--lc" as string]: l.color }}>
          <h4><i />{l.label}<small>{l.note}</small></h4>
          <div>
            {TOWNS.filter((t) => t.s === l.id).map((t) => (
              <figure key={t.n} title={`${t.n}: ${fmt(t.p)} people`}>
                <span style={{ width: r(t.p) * 2, height: r(t.p) * 2 }} />
                <figcaption><b>{t.n}</b><small>{fmt(t.p)}</small></figcaption>
              </figure>
            ))}
          </div>
        </div>
      ))}
      <div className="dm-lane" style={{ ["--lc" as string]: "var(--c-ood)" }}>
        <h4><i />Unseen layout<small>never in training, used as a stress test</small></h4>
        <div><figure><span className="ood" style={{ width: 46, height: 46 }} /><figcaption><b>wui_sprawl</b><small>synthetic</small></figcaption></figure></div>
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------ 3. the model */
function Qlora() {
  const layers = Array.from({ length: 6 })
  return (
    <svg className="dm-svg narrow" viewBox="0 0 560 272" role="img" aria-label="QLoRA: a large frozen model with a small trainable adapter">
      <text x="10" y="18" className="dm-ss">SITUATION (text)</text>
      <path d="M40 28 V58" className="dm-arrow" />
      <rect x="10" y="62" width="300" height="176" fill="hsl(var(--card))" stroke="hsl(var(--border))" />
      <text x="22" y="82" className="dm-st">Qwen3-8B · frozen · squeezed to 4 bits</text>
      {layers.map((_, i) => <rect key={i} x="22" y={94 + i * 22} width="276" height="16" fill="hsl(var(--muted))" stroke="hsl(var(--border))" />)}
      {layers.map((_, i) => <rect key={`a${i}`} x="318" y={96 + i * 22} width="46" height="12" fill="var(--c-dev)" opacity=".95" />)}
      {layers.map((_, i) => <path key={`l${i}`} d={`M298 ${102 + i * 22} H318`} stroke="var(--c-dev)" strokeWidth="1.5" strokeDasharray="3 3" />)}
      <text x="318" y="86" className="dm-st" fill="var(--c-dev)">LoRA adapter</text>
      <text x="318" y="236" className="dm-ss">trained · rank 32</text>
      <path d="M310 232 H420" className="dm-arrow" opacity="0" />
      <rect x="400" y="96" width="150" height="110" fill="hsl(var(--card))" stroke="var(--c-test)" />
      <text x="410" y="118" className="dm-st">PLAN (JSON)</text>
      <text x="410" y="138" className="dm-ss">evacuate Z16 → S02</text>
      <text x="410" y="154" className="dm-ss">set roads evac-only</text>
      <text x="410" y="170" className="dm-ss">deploy 6 crews</text>
      <text x="410" y="196" className="dm-ss" fill="var(--c-test)">checked by validator</text>
      <path d="M368 150 H398" className="dm-arrow" />
      <text x="10" y="264" className="dm-ss">only the amber part is trained, so it fits on ordinary GPUs</text>
    </svg>
  )
}

function Tokens() {
  const prompt = ["[TASK:plan]", "WEATHER", "wind 5.4 m/s", "ZONES", "Z06 2518 …", "ROADS", "R04 blocked", "SHELTERS", "S00 open"]
  const answer = ["{", "\"rationale\":", "\"…\"", "\"actions\":", "[ evacuate Z01 → S00 …", "]", "}", "<end>"]
  return (
    <div className="dm-tokens">
      <div><small>The question (ignored when learning)</small><p>{prompt.map((t) => <span key={t} className="mute">{t}</span>)}</p></div>
      <div><small>The answer (the only part it is graded on)</small><p>{answer.map((t) => <span key={t} className="hot">{t}</span>)}</p></div>
    </div>
  )
}

const SERVE = [
  { t: "Laptop", s: "dashboard + API" }, { t: "SSH tunnel", s: "private, localhost only" }, { t: "GPU server", s: "merged model, bf16" },
  { t: "Validator", s: "checks every answer" }, { t: "Dashboard", s: "shows the result" },
]

/* ------------------------------------------------------------------ 4. test walls */
function Walls() {
  return (
    <div className="dm-walls">
      <article>
        <svg viewBox="0 0 200 110" aria-hidden="true">
          <g fill="var(--c-train)"><circle cx="30" cy="30" r="9" /><circle cx="58" cy="52" r="6" /><circle cx="40" cy="78" r="12" /><circle cx="76" cy="26" r="5" /></g>
          <path d="M104 6 V104" stroke="hsl(var(--foreground))" strokeDasharray="4 4" />
          <g fill="var(--c-test)"><circle cx="140" cy="36" r="11" /><circle cx="168" cy="72" r="7" /></g>
        </svg>
        <h5>1 · Different towns</h5>
        <p>A town sits entirely in train <i>or</i> test. The model can't recognise a place it practised on. Almora and Estes Park are exam-only.</p>
      </article>
      <article>
        <svg viewBox="0 0 200 110" aria-hidden="true">
          <g stroke="var(--c-train)" fill="none" strokeWidth="2"><rect x="14" y="16" width="44" height="30" /><path d="M14 31 H58 M36 16 V46" /><path d="M72 18 L96 46 L72 46 Z" /></g>
          <g stroke="var(--c-ood)" fill="none" strokeWidth="2" strokeDasharray="3 3"><circle cx="150" cy="40" r="6" /><circle cx="176" cy="62" r="4" /><circle cx="132" cy="70" r="5" /><circle cx="164" cy="84" r="3" /><path d="M150 40 L176 62 M150 40 L132 70 M132 70 L164 84" /></g>
        </svg>
        <h5>2 · A layout it never saw</h5>
        <p>Training used grid and valley towns. <b>wui_sprawl</b>, a scattered wildland-urban layout, appears only in the stress test.</p>
      </article>
      <article>
        <svg viewBox="0 0 200 110" aria-hidden="true">
          <g fill="none" strokeWidth="2"><rect x="10" y="14" width="40" height="28" stroke="var(--c-train)" /><rect x="56" y="14" width="40" height="28" stroke="var(--c-dev)" /></g>
          <text x="30" y="32" textAnchor="middle" className="dm-ss">A</text><text x="76" y="32" textAnchor="middle" className="dm-ss">B</text>
          <text x="52" y="62" textAnchor="middle" className="dm-ss">pick labels</text>
          <rect x="116" y="14" width="74" height="28" fill="var(--c-test)" opacity=".25" stroke="var(--c-test)" strokeWidth="2" />
          <text x="153" y="32" textAnchor="middle" className="dm-ss">C</text>
          <text x="153" y="62" textAnchor="middle" className="dm-ss">grades only</text>
          <path d="M104 6 V100" stroke="hsl(var(--foreground))" strokeDasharray="4 4" />
        </svg>
        <h5>3 · A simulator it never saw</h5>
        <p>Labels were picked with simulators A and B. Simulator <b>C</b> was never used for labels, so it can't be gamed.</p>
      </article>
    </div>
  )
}

/* ------------------------------------------------------------------ 5. trust */
const TRUST = [
  { big: "200 / 200", t: "sampled labels re-checked", d: "We rebuilt a sample of labels from scratch. All were valid under the simulator's scoring." },
  { big: "0", t: "repeated prompts in 7,000", d: "No duplicates, and no town shared between train and test." },
  { big: "0", t: "rule violations in 143 runs", d: "People are conserved (protected + lost + stranded = total), results repeat exactly, nothing goes negative." },
  { big: "72%", t: "same winning plan across simulators", d: "The best plan under A+B is also best under the unseen simulator C. The ordering of plans holds up." },
  { big: "100%", t: "evacuating beats doing nothing", d: "In all 36 threatened scenarios, the simulator agrees that acting saves lives." },
]

/* ------------------------------------------------------------------ page */
export default function DataModel() {
  return (
    <div className="dm">
      <header className="dm-hero">
        <small>Data &amp; Model</small>
        <h1>How we built it, <em>and why you can trust it</em></h1>
        <p>No dataset of "wildfire situation → evacuation plan that worked" exists, so we made one. One rule runs through everything: <b>an answer only becomes training data if a simulator measured it.</b></p>
        <ul className="dm-kpis">
          <li><b>7,000</b><span>training examples</span></li>
          <li><b>9.8M</b><span>tokens</span></li>
          <li><b>11</b><span>real towns</span></li>
          <li><b>3</b><span>simulators</span></li>
          <li><b>8B</b><span>parameter open model</span></li>
        </ul>
      </header>

      <Chapter n="01" kicker="The recipe" title={<>Every answer is <em>measured</em>, not guessed</>} lead="This is the production line for one training example. Nothing is written by hand and nothing is trusted until it has been simulated.">
        <Recipe />
        <Takeaway>We make a town and a fire, try many different plans, throw out the impossible ones, test the rest against many versions of the fire, and keep the winner as the "correct answer" the model will learn.</Takeaway>
      </Chapter>

      <Chapter n="02" kicker="The worlds" title={<>Real towns, <em>real weather</em></>} lead="Training worlds are a mix of invented layouts and 11 real towns built from open data. Bubble size is population.">
        <Towns />
        <div className="dm-sources">
          <div><b>Roads, buildings, shelters</b><span>OpenStreetMap, saved exactly as received with a SHA-256 hash</span></div>
          <div><b>Population</b><span>census figure, spread over zones by building density</span></div>
          <div><b>Weather</b><span>real hourly history from the Open-Meteo archive; fuel dryness computed from it</span></div>
          <div><b>Fire start</b><span>generated for each scenario, with wind, spread and timing varied</span></div>
        </div>
        <Takeaway>The towns look like real places because they are built from real maps and weather. Anyone can rebuild them offline, because the raw data is stored with fingerprints.</Takeaway>
      </Chapter>

      <Chapter n="03" kicker="The dataset" title={<>What is <em>in</em> it</>} lead="One model learns five skills. Each example is a situation plus a measured best answer.">
        <div className="dm-grid2">
          <div className="dm-card">
            <h3>Five skills in one model</h3>
            <Donut size={176} center="7,000" sub="examples" parts={[
              { label: "Plan", value: 40, color: "var(--c-train)" }, { label: "Replan: keep or revise", value: 20, color: "var(--c-dev)" },
              { label: "Hedge: uncertain report", value: 15, color: "var(--c-test)" }, { label: "Tools: what to look up", value: 15, color: "var(--c-ood)" },
              { label: "Scenario: text → world", value: 10, color: "hsl(var(--muted-foreground))" },
            ]} />
          </div>
          <div className="dm-card">
            <h3>Difficulty of training fires</h3>
            <Bars rows={[
              { label: "Trivial", value: 201, color: "var(--c-test)", note: "easy cases" },
              { label: "Moderate", value: 1024, color: "var(--c-dev)" },
              { label: "Serious", value: 1244, color: "var(--c-train)" },
              { label: "Severe", value: 892, color: "hsl(var(--bad))", note: "most lives at stake" },
            ]} />
            <p className="dm-fine">We deliberately over-sample serious and severe fires. Random fires are mostly easy.</p>
          </div>
          <div className="dm-card">
            <h3>Who wins the label (plan task)</h3>
            <Donut size={150} center="2,800" sub="plan labels" parts={[
              { label: "Simple rule", value: 1389, color: "var(--c-dev)" }, { label: "Simulator-guided search", value: 837, color: "var(--c-train)" }, { label: "Optimiser (OR-Tools)", value: 574, color: "var(--c-test)" },
            ]} />
          </div>
          <div className="dm-card">
            <h3>Files and sizes</h3>
            <Bars rows={[
              { label: "Training", value: 7000, color: "var(--c-train)" }, { label: "Preference pairs (DPO)", value: 4996, color: "var(--c-dev)" },
              { label: "Held-out test", value: 400, color: "var(--c-test)" }, { label: "Unseen layout test", value: 400, color: "var(--c-ood)" }, { label: "Dev (monitoring)", value: 500, color: "hsl(var(--muted-foreground))" },
            ]} />
          </div>
        </div>
        <Takeaway>Plan writing is the biggest part (40%), but the model also learns when to change a plan, how to plan under doubt, which information to fetch, and how to turn a description into a testable world.</Takeaway>
      </Chapter>

      <Chapter n="04" kicker="The model" title={<>A small add-on on top of <em>an open model</em></>} lead="We did not train a model from scratch. We taught an existing open model one new job, cheaply, on our own GPUs.">
        <Qlora />
        <div className="dm-specs">
          {[["Base model", "Qwen3-8B (open weights)"], ["Method", "QLoRA: 4-bit base, small adapter"], ["Adapter", "rank 32 · alpha 64 · dropout 0.05"], ["Trained on", "all linear layers"],
            ["Schedule", "2 epochs · lr 1e-4 · cosine"], ["Learns from", "answer tokens only"], ["Dev loss", "0.0452 → 0.0429"], ["For serving", "adapter merged, bf16"]].map(([k, v]) => <div key={k}><small>{k}</small><b>{v}</b></div>)}
        </div>
        <Tokens />
        <Takeaway>The model reads the whole situation but is only graded on the plan it writes. Only the small amber adapter changes, which is why this fits on ordinary GPUs and why anyone can reproduce it.</Takeaway>
      </Chapter>

      <Chapter n="05" kicker="Input and output" title={<>What goes in, <em>what comes out</em></>} lead="The model reads a plain-text situation and replies with strict JSON. It can only use ids that exist in this world.">
        <div className="dm-io">
          <pre aria-label="situation example"><small>IN · situation (shortened, real Almora world)</small>{`WEATHER wind=5.4m/s from 279deg temp=31C rh=21%
ZONES id pop vulnerable fire_now fire_eta_min
Z06 2518 302 1 49        ← fire already here
Z01 10852 1302 0 239
ROADS id from to capacity_vph status
R04 Z01 Z06 2400 blocked
R08 Z04 Z05 2400 open
R09 Z04 Z06 900 open
R10 Z05 Z07 2400 open
SHELTERS id zone free_capacity status
S00 Z07 8117 open
RESOURCES RES00 fire_crew 10 Z01 …`}</pre>
          <div className="dm-mid" aria-hidden="true"><span>model</span><svg viewBox="0 0 60 24"><path d="M2 12 H52 M44 4 L54 12 L44 20" fill="none" stroke="currentColor" strokeWidth="2" /></svg></div>
          <pre aria-label="plan example"><small>OUT · plan (passes the validator on this world)</small>{`{ "rationale": "Fire is already in Z06 and R04 is
    blocked, so move Z06 out via R09, R08, R10 …",
  "assumptions": [],
  "actions": [
   { "type": "issue_alert", "zone_ids": ["Z06"] },
   { "type": "evacuate_zone", "zone_id": "Z06",
     "shelter_id": "S00",
     "route_road_ids": ["R09","R08","R10"] },
   { "type": "set_road_rule", "road_id": "R09",
     "rule": "evacuation_only" },
   { "type": "deploy_resource", "resource_id": "RES00",
     "quantity": 4, "target_zone_id": "Z06" } ] }`}</pre>
        </div>
        <p className="dm-fine">The plan is in the exact format the model writes, and it passes the validator on this Almora world: R09 → R08 → R10 is an unbroken chain from Z06 to the shelter's zone Z07, and S00 has room for the 2,518 people. Only five action types exist: alert, evacuate, road rule, deploy, open shelter. The model cannot invent a sixth.</p>
        <div className="dm-serve" aria-label="how a request travels">
          {SERVE.map((s, i) => <div key={s.t}><b>{s.t}</b><small>{s.s}</small>{i < SERVE.length - 1 && <i aria-hidden="true">→</i>}</div>)}
        </div>
      </Chapter>

      <Chapter n="06" kicker="The exam" title={<>Three walls between <em>practice and exam</em></>} lead="A model that has seen the answers will always look good. These walls make sure the test data is genuinely new.">
        <Walls />
        <div className="dm-grid2">
          <div className="dm-card">
            <h3>What the dashboard is graded on (quick set)</h3>
            <Bars rows={[
              { label: "Plan", value: 40, color: "var(--c-train)" }, { label: "Replan", value: 25, color: "var(--c-dev)" }, { label: "Scenario", value: 20, color: "hsl(var(--muted-foreground))" },
              { label: "Hedge", value: 15, color: "var(--c-test)" }, { label: "Tools", value: 15, color: "var(--c-ood)" },
            ]} unit="" />
            <p className="dm-fine">115 held-out prompts, taken from the 400-prompt test set. Real towns make up about 60% of the test worlds.</p>
          </div>
          <div className="dm-card">
            <h3>Where the numbers on the Overview come from</h3>
            <ol className="dm-ol">
              <li>The model answers each held-out prompt once.</li>
              <li>The validator checks it before anything is scored.</li>
              <li>The simulator scores it on A, B and the unseen C.</li>
              <li>Bars were fixed <b>before</b> we saw any result.</li>
            </ol>
          </div>
        </div>
        <Takeaway>If the model only memorised the training towns, it would fail here. The test uses different towns, a different layout and a different simulator.</Takeaway>
      </Chapter>

      <Chapter n="07" kicker="Trust" title={<>Why <em>trust</em> the data</>} lead="Five checks anyone can rerun. Each number comes from a file in the repository.">
        <div className="dm-trust">
          {TRUST.map((t, i) => (
            <motion.article key={t.t} initial={{ opacity: 0, y: 18 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: (i % 3) * 0.08, duration: 0.6, ease: EASE }}>
              <b>{t.big}</b><h5>{t.t}</h5><p>{t.d}</p>
            </motion.article>
          ))}
        </div>
      </Chapter>

      <Chapter n="08" kicker="Check it yourself" title={<>Every number has <em>a file behind it</em></>} lead="Every figure on this page is taken from these files. Open any of them to see the source.">
        <div className="dm-files">
          <small>Where to check</small>
          <span>data/mix_v2/DATASHEET.md</span><span>data/mix_v2/report.json</span><span>data/mix_v2/REVIEW_PACK.md</span>
          <span>data/validation/validation_report.md</span><span>finetune_kit/train.py</span><span>PIVOT_STORY.md</span>
        </div>
      </Chapter>
    </div>
  )
}
