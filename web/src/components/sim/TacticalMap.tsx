import { useEffect, useMemo, useRef, useState } from "react"
import { Crosshair, Minus, Plus } from "lucide-react"
import type { Sim, World } from "@/lib/api"

/* A fixed, north-up incident map. Nothing moves unless the viewer pans or zooms.
   Honest about what it is: zone centres and road links are schematic (no terrain, no road shapes), and the
   burning area is interpolated between the simulator's per-zone fire arrival times. Outcome numbers elsewhere
   on the page come straight from simulate(). */

type Props = { world: World; sim: Sim | null; t: number; selected: string | null; onSelect: (id: string | null) => void }

const GW = 120
const GH = 76
const INK = "#0a0806"
const BONE = "#efe6d3"
const SMOKE = "#9a8e7c"
const EMBER = "#ff5a1f"
const AMBER = "#ffb53d"
const ROUTE = "#43ffa8"
const HOT = "#ff4a3a"
const MONO = '"Martian Mono", "Martian Mono Variable", ui-monospace, monospace'

const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x))

function niceStep(span: number, parts: number) {
  const raw = span / parts
  const p = Math.pow(10, Math.floor(Math.log10(raw)))
  const m = raw / p
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p
}

/* line segments (in grid coordinates) where the interpolated fire-arrival field crosses `level` minutes */
function isolines(f: Float32Array, level: number): number[][] {
  const segs: number[][] = []
  const v = (i: number, j: number) => f[j * GW + i]
  const lerp = (p: number, q: number) => (q === p ? 0.5 : (level - p) / (q - p))
  for (let j = 0; j < GH - 1; j++) {
    for (let i = 0; i < GW - 1; i++) {
      const a = v(i, j), b = v(i + 1, j), c = v(i + 1, j + 1), d = v(i, j + 1) // top-left, top-right, bottom-right, bottom-left
      const idx = (a > level ? 8 : 0) | (b > level ? 4 : 0) | (c > level ? 2 : 0) | (d > level ? 1 : 0)
      if (idx === 0 || idx === 15) continue
      const T = [i + lerp(a, b) + 0.5, j + 0.5], R = [i + 1.5, j + lerp(b, c) + 0.5], B = [i + lerp(d, c) + 0.5, j + 1.5], L = [i + 0.5, j + lerp(a, d) + 0.5]
      switch (idx) {
        case 1: case 14: segs.push([...L, ...B]); break
        case 2: case 13: segs.push([...B, ...R]); break
        case 3: case 12: segs.push([...L, ...R]); break
        case 4: case 11: segs.push([...T, ...R]); break
        case 5: segs.push([...L, ...T], [...B, ...R]); break
        case 6: case 9: segs.push([...T, ...B]); break
        case 7: case 8: segs.push([...L, ...T]); break
        case 10: segs.push([...L, ...B], [...T, ...R]); break
      }
    }
  }
  return segs
}

export default function TacticalMap({ world, sim, t, selected, onSelect }: Props) {
  const wrap = useRef<HTMLDivElement>(null)
  const cv = useRef<HTMLCanvasElement>(null)
  const fireCv = useRef<HTMLCanvasElement | null>(null)
  const view = useRef({ z: 1, px: 0, py: 0 })
  const drag = useRef<{ x: number; y: number; px: number; py: number; moved: boolean } | null>(null)
  const [size, setSize] = useState({ w: 800, h: 600 })
  const [hover, setHover] = useState<string | null>(null)
  const [tick, setTick] = useState(0)
  const bump = () => setTick((n) => n + 1)

  const geo = useMemo(() => {
    const xs = world.zones.map((z) => z.x)
    const ys = world.zones.map((z) => z.y)
    const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys)
    const sx = Math.max(maxX - minX, 600), sy = Math.max(maxY - minY, 600)
    const px = sx * 0.16, py = sy * 0.16
    return { cx: (minX + maxX) / 2, cy: (minY + maxY) / 2, bx0: minX - px, bx1: maxX + px, by0: minY - py, by1: maxY + py, spanX: sx + 2 * px, spanY: sy + 2 * py, maxPop: Math.max(...world.zones.map((z) => z.pop), 1) }
  }, [world])

  const etaOf = (id: string) => {
    const e = sim ? sim.fire_eta_min[id] : world.zones.find((z) => z.id === id)?.eta
    return e == null || !Number.isFinite(e) ? null : e
  }

  /* burning-area field: inverse-distance interpolation of the zones' fire arrival times */
  const field = useMemo(() => {
    const horizon = sim?.horizon_min ?? world.params.horizon_min
    const raw = world.zones.map((z) => ({ x: z.x, y: z.y, e: sim ? sim.fire_eta_min[z.id] : z.eta }))
    const any = raw.some((p) => p.e != null && Number.isFinite(p.e))
    const pts = raw.map((p) => ({ x: p.x, y: p.y, e: p.e == null || !Number.isFinite(p.e) ? horizon * 3 : (p.e as number) }))
    const f = new Float32Array(GW * GH)
    const soft = (geo.spanX * 0.02) ** 2
    for (let j = 0; j < GH; j++) {
      const y = geo.by1 - ((j + 0.5) / GH) * (geo.by1 - geo.by0)
      for (let i = 0; i < GW; i++) {
        const x = geo.bx0 + ((i + 0.5) / GW) * (geo.bx1 - geo.bx0)
        let sw = 0, se = 0
        for (const p of pts) {
          const dx = x - p.x, dy = y - p.y
          const w = 1 / (dx * dx + dy * dy + soft)
          sw += w; se += w * p.e
        }
        f[j * GW + i] = se / sw
      }
    }
    return { f, any }
  }, [world, sim, geo])

  /* fire-arrival isochrones every hour: where the simulator says the fire is by then */
  const iso = useMemo(() => {
    const horizon = sim?.horizon_min ?? world.params.horizon_min
    const toWorld = (gx: number, gy: number): [number, number] => [geo.bx0 + (gx / GW) * (geo.bx1 - geo.bx0), geo.by1 - (gy / GH) * (geo.by1 - geo.by0)]
    const out: { level: number; segs: [number, number, number, number][] }[] = []
    if (!field.any) return out
    for (let level = 60; level < horizon; level += 60) {
      const segs = isolines(field.f, level).map((q) => [...toWorld(q[0], q[1]), ...toWorld(q[2], q[3])] as [number, number, number, number])
      if (segs.length > 3) out.push({ level, segs })
    }
    return out
  }, [field, geo, sim, world])

  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const ro = new ResizeObserver(() => setSize({ w: Math.max(200, el.clientWidth), h: Math.max(200, el.clientHeight) }))
    ro.observe(el)
    setSize({ w: Math.max(200, el.clientWidth), h: Math.max(200, el.clientHeight) })
    return () => ro.disconnect()
  }, [])

  useEffect(() => { view.current = { z: 1, px: 0, py: 0 }; bump() }, [world])

  // transform helpers (north up: world +y is screen up)
  const cyS = size.h / 2 - 12 // keep the map clear of the transport bar
  const s0 = Math.min(size.w / geo.spanX, (size.h - 130) / geo.spanY)
  const toScreen = (x: number, y: number, v = view.current): [number, number] => [size.w / 2 + (x - geo.cx) * s0 * v.z + v.px, cyS - (y - geo.cy) * s0 * v.z + v.py]
  const radius = (pop: number) => (4 + Math.sqrt(pop / geo.maxPop) * 14) * (0.85 + 0.15 * view.current.z)

  const hitZone = (mx: number, my: number) => {
    let best: string | null = null, bd = 1e9
    for (const z of world.zones) {
      const [sx, sy] = toScreen(z.x, z.y)
      const d = Math.hypot(mx - sx, my - sy)
      if (d < radius(z.pop) + 8 && d < bd) { bd = d; best = z.id }
    }
    return best
  }

  /* ----------------------------------------------------------------- draw */
  useEffect(() => {
    const c = cv.current
    if (!c) return
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    c.width = Math.round(size.w * dpr)
    c.height = Math.round(size.h * dpr)
    const ctx = c.getContext("2d")
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    const v = view.current
    const W = size.w, H = size.h
    const P = (x: number, y: number) => toScreen(x, y, v)

    // ground
    ctx.fillStyle = INK
    ctx.fillRect(0, 0, W, H)
    const vg = ctx.createRadialGradient(W / 2, H / 2, Math.min(W, H) * 0.2, W / 2, H / 2, Math.max(W, H) * 0.75)
    vg.addColorStop(0, "rgba(60,40,26,.28)"); vg.addColorStop(1, "rgba(0,0,0,.55)")
    ctx.fillStyle = vg
    ctx.fillRect(0, 0, W, H)

    // metric grid with labelled axes
    const wx0 = geo.cx + (0 - W / 2 - v.px) / (s0 * v.z), wx1 = geo.cx + (W - W / 2 - v.px) / (s0 * v.z)
    const wy1 = geo.cy - (0 - cyS - v.py) / (s0 * v.z), wy0 = geo.cy - (H - cyS - v.py) / (s0 * v.z)
    const step = niceStep(wx1 - wx0, 7)
    ctx.lineWidth = 1
    ctx.font = `9px ${MONO}`
    ctx.fillStyle = "rgba(154,142,124,.7)"
    for (let gx = Math.ceil(wx0 / step) * step; gx <= wx1; gx += step) {
      const [sx] = P(gx, 0)
      ctx.strokeStyle = "rgba(239,230,211,.055)"; ctx.beginPath(); ctx.moveTo(sx, 0); ctx.lineTo(sx, H); ctx.stroke()
      ctx.fillText(`${(gx / 1000).toFixed(step < 1000 ? 1 : 0)}`, sx + 3, H - 6)
    }
    for (let gy = Math.ceil(wy0 / step) * step; gy <= wy1; gy += step) {
      const [, sy] = P(0, gy)
      ctx.strokeStyle = "rgba(239,230,211,.055)"; ctx.beginPath(); ctx.moveTo(0, sy); ctx.lineTo(W, sy); ctx.stroke()
      ctx.fillText(`${(gy / 1000).toFixed(step < 1000 ? 1 : 0)}`, 4, sy - 3)
    }

    // burning area
    if (field.any) {
      let off = fireCv.current
      if (!off) { off = document.createElement("canvas"); off.width = GW; off.height = GH; fireCv.current = off }
      const octx = off.getContext("2d")
      if (octx) {
        const img = octx.createImageData(GW, GH)
        for (let k = 0; k < GW * GH; k++) {
          const d = t - field.f[k]
          let r = 0, g = 0, b = 0, a = 0
          if (d >= 0) {
            const heat = Math.exp(-d / 12)
            const core = Math.exp(-d / 3)
            r = 40 + 215 * heat; g = 26 + 70 * heat + 120 * core; b = 20 + 11 * heat + 30 * core
            a = 0.5 + 0.45 * heat
          } else if (d > -16) {
            r = 255; g = 181; b = 61; a = (1 + d / 16) * 0.22
          }
          img.data[k * 4] = r; img.data[k * 4 + 1] = g; img.data[k * 4 + 2] = b; img.data[k * 4 + 3] = a * 255
        }
        octx.putImageData(img, 0, 0)
        const [x0, y0] = P(geo.bx0, geo.by1)
        const [x1, y1] = P(geo.bx1, geo.by0)
        ctx.save()
        ctx.imageSmoothingEnabled = true
        ctx.imageSmoothingQuality = "high"
        ctx.filter = "blur(3px)"
        ctx.drawImage(off, x0, y0, x1 - x0, y1 - y0)
        ctx.restore()
      }
    }

    // isochrones (every hour) and the live fire front
    if (field.any) {
      ctx.save()
      ctx.lineWidth = 1
      ctx.setLineDash([3, 5])
      ctx.strokeStyle = "rgba(255,181,61,.32)"
      ctx.font = `9px ${MONO}`
      ctx.fillStyle = "rgba(255,181,61,.75)"
      const labelled: [number, number][] = []
      for (const ring of iso) {
        ctx.beginPath()
        for (const q of ring.segs) { const a = P(q[0], q[1]), b = P(q[2], q[3]); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]) }
        ctx.stroke()
        if (ring.segs.length < 8) continue
        const mid = ring.segs[Math.floor(ring.segs.length / 2)]
        const lp = P(mid[0], mid[1])
        if (labelled.some((q) => Math.hypot(q[0] - lp[0], q[1] - lp[1]) < 34)) continue // keep the labels from piling up
        labelled.push(lp)
        ctx.fillText(`${ring.level} min`, lp[0] + 4, lp[1] - 4)
      }
      ctx.setLineDash([])
      if (t > 1) {
        const front = isolines(field.f, t)
        const toW = (gx: number, gy: number): [number, number] => [geo.bx0 + (gx / GW) * (geo.bx1 - geo.bx0), geo.by1 - (gy / GH) * (geo.by1 - geo.by0)]
        ctx.shadowColor = AMBER; ctx.shadowBlur = 12; ctx.strokeStyle = "rgba(255,214,140,.95)"; ctx.lineWidth = 1.8
        ctx.beginPath()
        const pts: [number, number][] = []
        for (const q of front) {
          const a = P(...toW(q[0], q[1])), b = P(...toW(q[2], q[3]))
          ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1])
          pts.push([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
        }
        ctx.stroke()
        ctx.shadowBlur = 0
        // sparks lifted downwind off the front (deterministic in t, so a paused map is still)
        const wdir = world.weather.wind_dir_deg
        const th = (((wdir ?? 270) + 180) * Math.PI) / 180
        const wx = Math.sin(th), wy = -Math.cos(th)
        for (let k = 0; k < pts.length; k += 4) {
          const h = Math.abs(Math.sin(k * 12.9898 + Math.floor(t * 2) * 78.233)) % 1
          const age = h * 16
          ctx.globalAlpha = (1 - h) * 0.8
          ctx.fillStyle = h > 0.5 ? AMBER : EMBER
          ctx.beginPath(); ctx.arc(pts[k][0] + wx * age + (h - 0.5) * 6, pts[k][1] + wy * age - age * 0.4, 1.2 + (1 - h), 0, Math.PI * 2); ctx.fill()
        }
        ctx.globalAlpha = 1
      }
      ctx.restore()
    }

    const pos: Record<string, [number, number]> = {}
    for (const z of world.zones) pos[z.id] = P(z.x, z.y)

    // road links
    for (const r of world.roads) {
      const a = r.from ? pos[r.from] : null, b = r.to ? pos[r.to] : null
      if (!a || !b) continue
      const bad = r.status === "blocked", slow = r.status === "congested" || r.status === "restricted"
      ctx.lineWidth = 1 + Math.min(3, r.capacity_vph / 700)
      ctx.strokeStyle = bad ? HOT : slow ? "rgba(255,181,61,.75)" : "rgba(239,230,211,.28)"
      ctx.setLineDash(bad ? [6, 5] : r.status === "restricted" ? [2, 4] : [])
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke()
      if (bad) {
        const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2
        ctx.setLineDash([]); ctx.strokeStyle = HOT; ctx.lineWidth = 2
        ctx.beginPath(); ctx.moveTo(mx - 5, my - 5); ctx.lineTo(mx + 5, my + 5); ctx.moveTo(mx + 5, my - 5); ctx.lineTo(mx - 5, my + 5); ctx.stroke()
      }
    }
    ctx.setLineDash([])

    // planned evacuation routes, with flow
    const cohorts = sim?.cohorts ?? []
    ctx.lineCap = "round"
    for (const co of cohorts) {
      for (const l of co.legs) {
        const a = pos[l.from], b = pos[l.to]
        if (!a || !b) continue
        ctx.lineWidth = 6; ctx.strokeStyle = "rgba(67,255,168,.10)"
        ctx.setLineDash([]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke()
        ctx.lineWidth = 2; ctx.strokeStyle = ROUTE
        ctx.setLineDash(l.road ? [7, 9] : [2, 8]); ctx.lineDashOffset = -t * 2.2
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke()
      }
    }
    ctx.setLineDash([]); ctx.lineDashOffset = 0; ctx.lineCap = "butt"

    // zones
    const ranked = [...world.zones].sort((p, q) => q.pop - p.pop)
    const named = new Set(ranked.slice(0, v.z > 1.8 ? ranked.length : 8).map((z) => z.id))
    const pulse = 0.5 + 0.5 * Math.sin(t * 0.35)
    const labels: { id: string; name: string; pop: number; sx: number; sy: number; r: number; pri: number }[] = []
    for (const z of world.zones) {
      const [sx, sy] = pos[z.id]
      const e = etaOf(z.id)
      const burned = e != null && t >= e
      const soon = e != null && !burned && e - t < 90
      const r = radius(z.pop)
      ctx.beginPath(); ctx.arc(sx, sy, r, 0, Math.PI * 2)
      const zc = cohorts.find((c) => c.zone === z.id && c.legs.length)
      const zEnd = zc ? zc.legs[zc.legs.length - 1].t1 : 0
      const leftInTime = !!zc && e != null && zc.start < e // the evacuation was ordered before the fire arrived
      const caught = burned && !leftInTime && z.pop > 0
      ctx.fillStyle = caught ? "rgba(255,74,58,.30)" : burned ? "rgba(67,255,168,.12)" : zc && t >= zEnd ? "rgba(67,255,168,.16)" : zc && t >= zc.start ? "rgba(255,181,61,.14)" : "rgba(10,8,6,.78)"; ctx.fill()
      ctx.lineWidth = hover === z.id ? 2.5 : 1.5
      ctx.strokeStyle = caught ? HOT : burned ? ROUTE : soon ? AMBER : BONE
      ctx.globalAlpha = burned ? 1 : soon ? 0.7 + 0.3 * pulse : 0.85
      ctx.stroke(); ctx.globalAlpha = 1
      // vulnerable share as an inner wedge ring
      if (z.vulnerable > 0 && !burned) {
        ctx.beginPath(); ctx.arc(sx, sy, Math.max(2, r - 3.5), -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * Math.min(1, (z.vulnerable / Math.max(1, z.pop)) * 3))
        ctx.strokeStyle = "rgba(239,230,211,.45)"; ctx.lineWidth = 1.2; ctx.stroke()
      }
      // evacuation progress
      const co = cohorts.find((c) => c.zone === z.id && c.legs.length)
      if (co) {
        const end = co.legs[co.legs.length - 1].t1
        const prog = clamp((t - co.start) / Math.max(1, end - co.start), 0, 1)
        if (t >= co.start) {
          ctx.beginPath(); ctx.arc(sx, sy, r + 4, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * prog)
          ctx.strokeStyle = ROUTE; ctx.lineWidth = 2.2; ctx.stroke()
        } else {
          ctx.beginPath(); ctx.arc(sx, sy, r + 4, 0, Math.PI * 2); ctx.strokeStyle = "rgba(67,255,168,.25)"; ctx.setLineDash([2, 4]); ctx.lineWidth = 1; ctx.stroke(); ctx.setLineDash([])
        }
      }
      if (caught) {
        ctx.strokeStyle = HOT; ctx.lineWidth = 2
        ctx.beginPath(); ctx.moveTo(sx - 4, sy - 4); ctx.lineTo(sx + 4, sy + 4); ctx.moveTo(sx + 4, sy - 4); ctx.lineTo(sx - 4, sy + 4); ctx.stroke()
      } else if (burned) {
        ctx.strokeStyle = ROUTE; ctx.lineWidth = 2
        ctx.beginPath(); ctx.moveTo(sx - 4, sy); ctx.lineTo(sx - 1, sy + 3.5); ctx.lineTo(sx + 5, sy - 4); ctx.stroke()
      } else if (zc && t < zc.start && (e == null || e < 240)) {
        // ordered but not yet moving: a pulsing ring says "people are about to leave"
        ctx.strokeStyle = AMBER; ctx.globalAlpha = 0.25 + 0.35 * pulse; ctx.lineWidth = 1.5
        ctx.beginPath(); ctx.arc(sx, sy, r + 8 + 3 * pulse, 0, Math.PI * 2); ctx.stroke(); ctx.globalAlpha = 1
      }
      if (selected === z.id) {
        ctx.strokeStyle = EMBER; ctx.lineWidth = 1.5
        ctx.beginPath(); ctx.arc(sx, sy, r + 9, 0, Math.PI * 2); ctx.stroke()
        for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { ctx.beginPath(); ctx.moveTo(sx + dx * (r + 9), sy + dy * (r + 9)); ctx.lineTo(sx + dx * (r + 17), sy + dy * (r + 17)); ctx.stroke() }
      }
      if (named.has(z.id) || hover === z.id || selected === z.id) labels.push({ id: z.id, name: z.name, pop: z.pop, sx, sy, r, pri: selected === z.id ? 3 : hover === z.id ? 2 : 1 })
    }
    // zone labels, skipping any that would overlap one already placed
    ctx.textAlign = "center"
    const placed: [number, number, number, number][] = []
    for (const lb of labels.sort((a, b) => b.pri - a.pri || b.pop - a.pop)) {
      ctx.font = `600 10px ${MONO}`
      const nm = lb.name.length > 24 ? lb.name.slice(0, 23) + "…" : lb.name
      const w = ctx.measureText(nm).width + 6
      const box: [number, number, number, number] = [lb.sx - w / 2, lb.sy - lb.r - 22, lb.sx + w / 2, lb.sy + lb.r + 20]
      if (lb.pri === 1 && placed.some((q) => box[0] < q[2] && box[2] > q[0] && box[1] < q[3] && box[3] > q[1])) continue
      placed.push(box)
      ctx.fillStyle = BONE; ctx.fillText(nm, lb.sx, lb.sy - lb.r - 9)
      ctx.font = `9px ${MONO}`; ctx.fillStyle = SMOKE; ctx.fillText(lb.pop.toLocaleString(), lb.sx, lb.sy + lb.r + 15)
    }
    ctx.textAlign = "start"

    // shelters with live fill
    for (const s of world.shelters) {
      const zp = pos[s.zone]
      const zone = world.zones.find((q) => q.id === s.zone)
      if (!zp || !zone) continue
      const r = radius(zone.pop)
      const sx = zp[0] + r * 0.75 + 9, sy = zp[1] + r * 0.75 + 9
      const arrived = cohorts.filter((c) => c.shelter === s.id && c.legs.length && t >= c.legs[c.legs.length - 1].t1).reduce((a, c) => a + c.people, 0)
      const f = clamp((s.occupancy + arrived) / Math.max(1, s.capacity), 0, 1.2)
      const open = s.status === "open"
      ctx.fillStyle = open ? "rgba(67,255,168,.16)" : "rgba(154,142,124,.18)"
      ctx.strokeStyle = open ? ROUTE : SMOKE; ctx.lineWidth = 1.4
      ctx.fillRect(sx - 7, sy - 7, 14, 14); ctx.strokeRect(sx - 7, sy - 7, 14, 14)
      ctx.beginPath(); ctx.moveTo(sx - 3.5, sy); ctx.lineTo(sx + 3.5, sy); ctx.moveTo(sx, sy - 3.5); ctx.lineTo(sx, sy + 3.5); ctx.stroke()
      ctx.fillStyle = "rgba(239,230,211,.12)"; ctx.fillRect(sx - 12, sy + 10, 24, 3)
      ctx.fillStyle = f > 0.95 ? HOT : f > 0.75 ? AMBER : ROUTE
      ctx.fillRect(sx - 12, sy + 10, 24 * Math.min(1, f), 3)
    }

    // convoys, with short trails behind them
    const where = (co: Sim["cohorts"][number], tt: number): [number, number] | null => {
      const end = co.legs[co.legs.length - 1].t1
      const leg = co.legs.find((l) => tt <= l.t1) ?? co.legs[co.legs.length - 1]
      const f = tt >= end ? 1 : clamp((tt - leg.t0) / Math.max(0.1, leg.t1 - leg.t0), 0, 1)
      const a = pos[leg.from], b = pos[leg.to]
      return a && b ? [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f] : null
    }
    for (const co of cohorts) {
      if (!co.legs.length) continue
      const end = co.legs[co.legs.length - 1].t1
      const n = Math.min(14, Math.max(3, Math.round(co.people / 120)))
      for (let k = 0; k < n; k++) {
        const tt = t - k * 1.1
        if (tt < co.start) continue
        const here = where(co, tt)
        if (!here) continue
        const moving = tt < end
        if (moving) {
          const back = where(co, Math.max(co.start, tt - 2.4))
          if (back) { ctx.strokeStyle = "rgba(67,255,168,.35)"; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(back[0], back[1]); ctx.lineTo(here[0], here[1]); ctx.stroke() }
        }
        ctx.shadowColor = ROUTE; ctx.shadowBlur = moving ? 9 : 0
        ctx.globalAlpha = moving ? 1 : 0.45
        ctx.fillStyle = ROUTE
        ctx.beginPath(); ctx.arc(here[0], here[1], 2.3, 0, Math.PI * 2); ctx.fill()
      }
    }
    ctx.globalAlpha = 1; ctx.shadowBlur = 0

    // wind + north
    const wd = world.weather.wind_dir_deg, ws = world.weather.wind_speed_ms
    const cx0 = W / 2 - 70, cy0 = 40
    ctx.strokeStyle = "rgba(239,230,211,.4)"; ctx.lineWidth = 1
    ctx.beginPath(); ctx.arc(cx0, cy0, 17, 0, Math.PI * 2); ctx.stroke()
    ctx.fillStyle = SMOKE; ctx.font = `9px ${MONO}`; ctx.textAlign = "center"; ctx.fillText("N", cx0, cy0 - 21); ctx.textAlign = "start"
    ctx.beginPath(); ctx.moveTo(cx0, cy0 - 17); ctx.lineTo(cx0, cy0 - 12); ctx.stroke()
    if (wd != null) {
      const th = ((wd + 180) * Math.PI) / 180
      const dx = Math.sin(th), dy = -Math.cos(th)
      ctx.strokeStyle = AMBER; ctx.lineWidth = 2
      ctx.beginPath(); ctx.moveTo(cx0 - dx * 11, cy0 - dy * 11); ctx.lineTo(cx0 + dx * 11, cy0 + dy * 11); ctx.stroke()
      ctx.fillStyle = AMBER; ctx.beginPath()
      ctx.moveTo(cx0 + dx * 14, cy0 + dy * 14); ctx.lineTo(cx0 + dx * 6 - dy * 4, cy0 + dy * 6 + dx * 4); ctx.lineTo(cx0 + dx * 6 + dy * 4, cy0 + dy * 6 - dx * 4); ctx.fill()
      ctx.fillStyle = BONE; ctx.font = `10px ${MONO}`
      ctx.fillText(`WIND ${ws != null ? ws.toFixed(1) : "-"} m/s FROM ${Math.round(wd)}°`, cx0 + 28, cy0 + 3)
    }

    // scale bar
    const pxPerM = s0 * v.z
    const meters = niceStep(110 / pxPerM, 1)
    const len = meters * pxPerM
    const bx = 18, by = H - 22
    ctx.strokeStyle = BONE; ctx.lineWidth = 1.5
    ctx.beginPath(); ctx.moveTo(bx, by - 4); ctx.lineTo(bx, by); ctx.lineTo(bx + len, by); ctx.lineTo(bx + len, by - 4); ctx.stroke()
    ctx.fillStyle = BONE; ctx.font = `9px ${MONO}`
    ctx.fillText(meters >= 1000 ? `${meters / 1000} km` : `${meters} m`, bx + len + 8, by)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [size, world, sim, t, selected, hover, tick, field, geo, iso])

  /* ----------------------------------------------------------------- interaction */
  const zoomAt = (mx: number, my: number, factor: number) => {
    const v = view.current
    const nz = clamp(v.z * factor, 0.7, 8)
    const k = nz / v.z
    view.current = { z: nz, px: mx - size.w / 2 - (mx - size.w / 2 - v.px) * k, py: my - cyS - (my - cyS - v.py) * k }
    bump()
  }
  useEffect(() => {
    const el = cv.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return // plain scroll keeps scrolling the page
      e.preventDefault()
      const r = el.getBoundingClientRect()
      zoomAt(e.clientX - r.left, e.clientY - r.top, Math.exp(-e.deltaY * 0.0022))
    }
    el.addEventListener("wheel", onWheel, { passive: false })
    return () => el.removeEventListener("wheel", onWheel)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [size])

  const local = (e: React.PointerEvent) => { const r = (e.currentTarget as HTMLElement).getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top] as const }
  const onDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const [x, y] = local(e)
    drag.current = { x, y, px: view.current.px, py: view.current.py, moved: false }
    e.currentTarget.setPointerCapture(e.pointerId)
  }
  const onMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const [x, y] = local(e)
    const d = drag.current
    if (d) {
      if (Math.hypot(x - d.x, y - d.y) > 4) d.moved = true
      if (d.moved) { view.current = { ...view.current, px: d.px + x - d.x, py: d.py + y - d.y }; bump() }
      return
    }
    const h = hitZone(x, y)
    if (h !== hover) setHover(h)
  }
  const onUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = drag.current
    drag.current = null
    if (d && !d.moved) { const [x, y] = local(e); const h = hitZone(x, y); onSelect(h && h !== selected ? h : null) }
  }

  return (
    <div ref={wrap} className="absolute inset-0">
      <canvas ref={cv} role="img" aria-label="Incident map: zones, roads, shelters, fire area and evacuation convoys" style={{ width: size.w, height: size.h, cursor: drag.current?.moved ? "grabbing" : hover ? "pointer" : "grab", touchAction: "none" }} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerLeave={() => setHover(null)} onDoubleClick={() => { view.current = { z: 1, px: 0, py: 0 }; bump() }} />
      <div className="absolute bottom-20 right-4 flex flex-col gap-px">
        {[{ icon: <Plus />, label: "Zoom in", f: () => zoomAt(size.w / 2, size.h / 2, 1.4) }, { icon: <Minus />, label: "Zoom out", f: () => zoomAt(size.w / 2, size.h / 2, 1 / 1.4) }, { icon: <Crosshair />, label: "Reset view", f: () => { view.current = { z: 1, px: 0, py: 0 }; bump() } }].map((b) => (
          <button key={b.label} aria-label={b.label} onClick={b.f} className="grid h-8 w-8 place-items-center border border-border bg-background/80 text-foreground backdrop-blur transition-colors hover:border-primary hover:text-primary [&_svg]:size-3.5">{b.icon}</button>
        ))}
      </div>
      <div className="pointer-events-none absolute bottom-20 left-4 space-y-1 bg-background/70 px-3 py-2 text-[10px] uppercase tracking-[.14em] text-muted-foreground backdrop-blur">
        <div className="flex items-center gap-2"><span className="h-2 w-4" style={{ background: `linear-gradient(90deg,${EMBER},${AMBER})` }} />burning area</div>
        <div className="flex items-center gap-2"><span className="h-0.5 w-4" style={{ background: ROUTE }} />planned route</div>
        <div className="flex items-center gap-2"><span className="h-0.5 w-4" style={{ background: HOT }} />blocked road</div>
        <div className="flex items-center gap-2"><span className="h-2.5 w-2.5 border" style={{ borderColor: ROUTE }} />shelter fill</div>
      </div>
    </div>
  )
}
