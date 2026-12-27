import type { World } from "@/lib/api"
import type { Geo, LiveSim, LngLat } from "./types"

/* The simulator gives one fire arrival time per zone. Between zones the front is estimated: an ellipse stretched
   downwind from the upwind edge of the first zone hit, corrected so it reaches every zone exactly when simulated. */

export const N = 300
const HALF_KM = 7.5
const R = 6371008.8
const rad = Math.PI / 180

export type Frame = { w: number; s: number; e: number; n: number; lon0: number; lat0: number; half: number }

export function frameOf(geo: Geo): Frame {
  const [lon0, lat0] = geo.center
  const half = HALF_KM * 1000
  const dLat = half / R / rad, dLon = dLat / Math.cos(lat0 * rad)
  return { w: lon0 - dLon, e: lon0 + dLon, s: lat0 - dLat, n: lat0 + dLat, lon0, lat0, half }
}
export const toXY = (f: Frame, p: LngLat): [number, number] => [(p[0] - f.lon0) * rad * R * Math.cos(f.lat0 * rad), (p[1] - f.lat0) * rad * R]

const hash = (x: number, y: number) => { const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453; return s - Math.floor(s) }
function vnoise(x: number, y: number) {
  const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j
  const a = u * u * (3 - 2 * u), b = v * v * (3 - 2 * v)
  return (hash(i, j) * (1 - a) + hash(i + 1, j) * a) * (1 - b) + (hash(i, j + 1) * (1 - a) + hash(i + 1, j + 1) * a) * b
}
const fbm = (x: number, y: number) => vnoise(x, y) * 0.5 + vnoise(x * 2.1, y * 2.1) * 0.27 + vnoise(x * 4.3, y * 4.3) * 0.15 + vnoise(x * 9, y * 9) * 0.08

export function arrivalField(geo: Geo, world: World, sim: LiveSim, f: Frame): Float32Array {
  const horizon = sim.horizon_min
  const from = (world.weather.wind_dir_deg ?? 270) * rad
  const wx = -Math.sin(from), wy = -Math.cos(from) // downwind direction
  const zs = geo.zones.map((z) => { const [x, y] = toXY(f, [z.lon, z.lat]); const e = sim.fire_eta_min[z.id]; return { x, y, e: e == null || !Number.isFinite(e) ? null : e } })
  const out = new Float32Array(N * N).fill(1e6)
  const hit = zs.filter((z): z is { x: number; y: number; e: number } => z.e != null).sort((a, b) => a.e - b.e)
  if (!hit.length) return out
  const first = hit[0]
  let speed = 14
  const others = hit.slice(1).map((z) => Math.hypot(z.x - first.x, z.y - first.y) / Math.max(5, z.e - first.e)).sort((a, b) => a - b)
  if (others.length) speed = Math.min(45, Math.max(6, others[others.length >> 1]))
  const lead = Math.min(2600, Math.max(450, speed * first.e))
  const ox = first.x - wx * lead, oy = first.y - wy * lead
  const base = (x: number, y: number) => {
    const dx = x - ox, dy = y - oy
    const along = dx * wx + dy * wy, across = Math.abs(dx * wy - dy * wx)
    const a = along > 0 ? along : -along * 3.2
    return Math.hypot(a, across * 1.9) / speed
  }
  const res = zs.map((z) => ({ ...z, r: (z.e ?? Math.max(horizon * 1.5, base(z.x, z.y))) - base(z.x, z.y) }))
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const x = ((i + 0.5) / N * 2 - 1) * f.half, y = (1 - (j + 0.5) / N * 2) * f.half
    let sw = 1e-7, sr = 0, near = 1e12
    for (const z of res) {
      const d2 = (x - z.x) ** 2 + (y - z.y) ** 2
      const w = 1 / (d2 + 9000) ** 1.4
      sw += w; sr += w * z.r
      if (d2 < near) near = d2
    }
    const rough = (fbm(x / 620 + 31, y / 620 + 7) - 0.5) * Math.min(1, Math.sqrt(near) / 420)
    const b = base(x, y)
    out[j * N + i] = Math.max(1, b + sr / sw + rough * (34 + b * 0.5))
  }
  return out
}

export function sample(field: Float32Array, f: Frame, p: LngLat): number {
  const i = Math.floor(((p[0] - f.w) / (f.e - f.w)) * N), j = Math.floor(((f.n - p[1]) / (f.n - f.s)) * N)
  return i < 0 || j < 0 || i >= N || j >= N ? 1e6 : field[j * N + i]
}

/* colour by minutes since the front passed: flash of light, orange body, dying embers, char */
const STEPS = 2048, PER = 6, PRE = 60
const LUT = (() => {
  const l = new Uint8ClampedArray(STEPS * 4)
  const stops: [number, number[]][] = [
    [-10, [255, 80, 20, 0]], [-3, [255, 110, 30, 120]], [0, [255, 244, 196, 255]], [5, [255, 208, 96, 255]], [14, [255, 132, 32, 252]],
    [32, [226, 66, 16, 240]], [62, [122, 32, 14, 226]], [110, [40, 18, 13, 214]], [240, [16, 12, 11, 200]], [400, [13, 10, 10, 190]],
  ]
  for (let k = 0; k < STEPS; k++) {
    const d = (k - PRE) / PER
    let a = stops[0], b = stops[stops.length - 1]
    for (let q = 0; q < stops.length - 1; q++) if (d >= stops[q][0] && d <= stops[q + 1][0]) { a = stops[q]; b = stops[q + 1]; break }
    const u = d <= stops[0][0] ? 0 : Math.min(1, (d - a[0]) / Math.max(1e-6, b[0] - a[0]))
    for (let c = 0; c < 4; c++) l[k * 4 + c] = d <= stops[0][0] ? 0 : a[1][c] + (b[1][c] - a[1][c]) * u
  }
  return new Uint32Array(l.buffer)
})()
const JIT = (() => { const a = new Int8Array(N * N); for (let k = 0; k < a.length; k++) a[k] = Math.round((vnoise((k % N) / 2.2, Math.floor(k / N) / 2.2) - 0.5) * 40); return a })()

export class FirePainter {
  canvas = document.createElement("canvas")
  private ctx: CanvasRenderingContext2D
  private img: ImageData
  private px: Uint32Array
  field: Float32Array
  constructor(field: Float32Array) {
    this.field = field
    this.canvas.width = this.canvas.height = N
    this.ctx = this.canvas.getContext("2d")!
    this.img = this.ctx.createImageData(N, N)
    this.px = new Uint32Array(this.img.data.buffer)
  }
  private edge: number[] = []
  paint(t: number, phase: number) {
    const { field, px } = this, edge: number[] = []
    const sh = (Math.floor(phase * 9) * 397) % (N * N), M = N * N
    for (let k = 0; k < M; k++) {
      const d = t - field[k]
      if (d < -10) { px[k] = 0; continue }
      if (d > -2 && d < 13 && field[k] > 1.5) edge.push(k)
      const q = (d * PER + PRE + JIT[(k + sh) % M]) | 0
      px[k] = LUT[q < 0 ? 0 : q >= STEPS ? STEPS - 1 : q]
    }
    this.edge = edge
    this.ctx.putImageData(this.img, 0, 0)
  }
  /** a random grid cell on the burning front, or -1 */
  front(): number { return this.edge.length ? this.edge[(Math.random() * this.edge.length) | 0] : -1 }
}
