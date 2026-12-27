import * as THREE from "three"
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js"
import { toXY, type Frame } from "./fire"
import type { LngLat } from "./types"

/* People and convoys. Start times, routes, travel times and destinations come from the simulated run.
   The figures, vehicle types and escort cars are illustration: the simulator moves groups, not single vehicles. */

export type Trip = { zone: string; people: number; start: number; legs: { c: LngLat[]; t0: number; t1: number }[]; end: LngLat; homes: LngLat[]; leaves: [number, number][] }
export type Stay = { zone: string; homes: LngLat[]; eta: number | null }
export type Lift = { from: LngLat; to: LngLat; t0: number; t1: number; people: number; homes: LngLat[] }

const SPREAD = 42 // only used if the run did not record departures
const BOARD = 7 // minutes from leaving home to boarding
const MAX_P = 1400, MAX_V = 420
type P3 = { x: number; y: number; z: number; at: LngLat }
type Path = { p: P3[]; cum: number[]; len: number; legs: { d0: number; d1: number; t0: number; t1: number }[]; t0: number; t1: number }
type Kind = "cop" | "bus" | "car"
type Group = { path: Path; dep: number; arr: number; kinds: Kind[]; tint: number[]; seed: number }
type Walker = { home: P3; g: Group | null; slot: number; out: number; board: number; end: P3; ring: number; seed: number; lift: Lift | null; pick: P3 | null; eta: number | null }

/** the minute by which `n` people had left; rows are [end of step, people] */
const quantile = (rows: [number, number][], n: number) => { let a = 0; for (const [t, k] of rows) { if (a + k >= n) return t - 5 + (5 * (n - a)) / Math.max(1e-9, k); a += k } return rows[rows.length - 1][0] }
const rnd = (i: number) => { const s = Math.sin(i * 91.17 + 7.3) * 43758.5453; return s - Math.floor(s) }
const part = (g: THREE.BufferGeometry, color: string, x = 0, y = 0, z = 0) => {
  const q = g.index ? g.toNonIndexed() : g; q.translate(x, y, z); q.deleteAttribute("uv")
  const c = new THREE.Color(color), n = q.attributes.position.count, a = new Float32Array(n * 3)
  for (let i = 0; i < n; i++) c.toArray(a, i * 3)
  q.setAttribute("color", new THREE.BufferAttribute(a, 3)); return q
}
const box = (l: number, w: number, h: number, c: string, x: number, y: number, z: number) => part(new THREE.BoxGeometry(l, w, h), c, x, y, z)
/* sizes are in screen pixels at rest: one unit is one pixel on the ground, whatever the zoom */
const SHAPE: Record<Kind, () => THREE.BufferGeometry> = {
  car: () => mergeGeometries([box(13, 6, 3, "#ffffff", 0, 0, 2.4), box(7, 5.2, 2.6, "#20262b", -0.8, 0, 5.1), box(6, 4.8, 0.5, "#ffffff", -0.8, 0, 6.6), box(11, 6.4, 1.4, "#0c0c0c", 0, 0, 0.8)]),
  bus: () => mergeGeometries([box(27, 7.6, 6.4, "#ffb53d", 0, 0, 4.6), box(25, 7.9, 2.3, "#1d2429", 0, 0, 6), box(26.4, 7, 0.6, "#fff0cf", 0, 0, 8.1), box(23, 7.9, 1.4, "#0c0c0c", 0, 0, 0.8), box(0.6, 6.4, 3, "#1d2429", 13.6, 0, 5.6)]),
  cop: () => mergeGeometries([box(14, 6.2, 3.1, "#f6f4ee", 0, 0, 2.5), box(5, 6.5, 2.6, "#14181c", -0.5, 0, 2.7), box(7, 5.3, 2.6, "#14181c", -0.8, 0, 5.2), box(1.6, 5, 1.1, "#e8f0ff", -0.6, 0, 7), box(12, 6.6, 1.4, "#0c0c0c", 0, 0, 0.8)]),
}
const LEN: Record<Kind, number> = { car: 19, bus: 33, cop: 20 }
const PAINT = ["#efe6d3", "#b9c4cb", "#8b2f22", "#38546b", "#d9d2c3", "#5c6a5a"].map((c) => new THREE.Color(c))
const WHITE = new THREE.Color("#ffffff"), WAIT = new THREE.Color("#ffe2ad"), WALK = new THREE.Color("#ffb53d"), SAFE = new THREE.Color("#43ffa8"), LOST = new THREE.Color("#4a332c")

export class Crowd {
  root = new THREE.Group()
  private f: Frame
  private elev: (p: LngLat) => number | null
  private folk: THREE.InstancedMesh
  private cars: Record<Kind, THREE.InstancedMesh>
  private cones: THREE.InstancedMesh
  private lamps: THREE.Points
  private rings: THREE.InstancedMesh
  private groups: Group[] = []
  private walkers: Walker[] = []
  private pts: P3[] = []
  private turn = 0
  private trips: { trip: Trip; path: Path }[] = []
  private m = new THREE.Matrix4(); private q = new THREE.Quaternion(); private v = new THREE.Vector3(); private s = new THREE.Vector3(); private up = new THREE.Vector3(0, 0, 1)

  constructor(f: Frame, elev: (p: LngLat) => number | null) {
    this.f = f; this.elev = elev
    const mat = new THREE.MeshLambertMaterial({ vertexColors: true, emissive: "#2a221a" })
    const inst = (g: THREE.BufferGeometry, m: THREE.Material, n: number) => { const o = new THREE.InstancedMesh(g, m, n); o.count = 0; o.frustumCulled = false; o.setColorAt(0, WHITE); this.root.add(o); return o }
    const limb = new THREE.CylinderGeometry(1.5, 1, 4, 6), body = new THREE.CylinderGeometry(1.3, 1.9, 4.4, 7), head = new THREE.SphereGeometry(1.45, 8, 6)
    for (const g of [limb, body]) g.rotateX(Math.PI / 2)
    this.folk = inst(mergeGeometries([part(limb, "#8d8172", 0, 0, 2), part(body, "#ffffff", 0, 0, 5.8), part(head, "#fff3e2", 0, 0, 9.3)]), mat, MAX_P)
    this.cars = { car: inst(SHAPE.car(), mat, MAX_V), bus: inst(SHAPE.bus(), mat, MAX_V), cop: inst(SHAPE.cop(), mat, MAX_V) }
    // headlight pools on the road
    const c = document.createElement("canvas"); c.width = 64; c.height = 32
    const x = c.getContext("2d")!, img = x.createImageData(64, 32)
    for (let j = 0; j < 32; j++) for (let i = 0; i < 64; i++) { const u = i / 63, w = 0.18 + u * 0.82, d = Math.abs(j / 15.5 - 1) / w; img.data.set([255, 226, 170, 255 * Math.max(0, 1 - d * d) * Math.pow(1 - u, 1.5) * Math.min(1, u * 9)], (j * 64 + i) * 4) }
    x.putImageData(img, 0, 0)
    const pool = new THREE.PlaneGeometry(38, 24); pool.translate(25, 0, 1)
    this.cones = inst(pool, new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, opacity: 0.75, depthWrite: false, blending: THREE.AdditiveBlending }), MAX_V)
    this.rings = inst(new THREE.RingGeometry(0.86, 1, 48), new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.8, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide }), 40)
    const lg = new THREE.BufferGeometry()
    lg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAX_V * 9), 3)); lg.setAttribute("tint", new THREE.BufferAttribute(new Float32Array(MAX_V * 9), 3)); lg.setAttribute("size", new THREE.BufferAttribute(new Float32Array(MAX_V * 3), 1))
    this.lamps = new THREE.Points(lg, new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      vertexShader: "attribute vec3 tint; attribute float size; varying vec3 c; void main(){ c=tint; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); gl_PointSize=size; }",
      fragmentShader: "varying vec3 c; void main(){ float d=length(gl_PointCoord-.5)*2.; float a=pow(max(0.,1.-d),2.2); gl_FragColor=vec4(c*a,a*.6); }",
    }))
    this.lamps.frustumCulled = false; this.root.add(this.lamps)
  }

  private pt(at: LngLat): P3 { const [x, y] = toXY(this.f, at), p = { x, y, z: this.elev(at) ?? 0, at }; this.pts.push(p); return p }
  /** better terrain arrived: put everything back on the ground */
  settle() { for (const p of this.pts) p.z = this.elev(p.at) ?? p.z }

  private path(t: Trip): Path {
    const p: P3[] = [], cum: number[] = [], legs: Path["legs"] = []
    for (const l of t.legs) {
      const d0 = cum[cum.length - 1] ?? 0
      l.c.forEach((c, i) => {
        const a = l.c[i - 1]
        const cuts = a ? Math.max(1, Math.ceil(Math.hypot(...((u, w) => [u[0] - w[0], u[1] - w[1]])(toXY(this.f, a), toXY(this.f, c))) / 60)) : 1
        for (let k = 1; k <= cuts; k++) {
          const q = this.pt(a ? [a[0] + ((c[0] - a[0]) * k) / cuts, a[1] + ((c[1] - a[1]) * k) / cuts] : c), prev = p[p.length - 1]
          cum.push(prev ? cum[cum.length - 1] + Math.hypot(q.x - prev.x, q.y - prev.y) : 0); p.push(q)
        }
      })
      legs.push({ d0, d1: cum[cum.length - 1], t0: l.t0, t1: l.t1 })
    }
    return { p, cum, len: cum[cum.length - 1], legs, t0: legs[0].t0, t1: legs[legs.length - 1].t1 }
  }
  private dist(p: Path, t: number) {
    if (t <= p.t0) return 0
    for (const l of p.legs) if (t < l.t1) return l.d0 + (l.d1 - l.d0) * Math.max(0, (t - l.t0) / Math.max(0.01, l.t1 - l.t0))
    return p.len
  }
  private at(p: Path, d: number, out: { x: number; y: number; z: number; a: number }) {
    d = Math.min(p.len, Math.max(0, d))
    let lo = 0, hi = p.cum.length - 1
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (p.cum[mid] <= d) lo = mid; else hi = mid }
    const a = p.p[lo], b = p.p[hi], u = (d - p.cum[lo]) / Math.max(1e-6, p.cum[hi] - p.cum[lo])
    out.x = a.x + (b.x - a.x) * u; out.y = a.y + (b.y - a.y) * u; out.z = a.z + (b.z - a.z) * u
    if (Math.hypot(b.x - a.x, b.y - a.y) > 0.5) out.a = Math.atan2(b.y - a.y, b.x - a.x)
    return out
  }

  set(trips: Trip[], stays: Stay[], lifts: Lift[]) {
    this.pts = []; this.groups = []; this.walkers = []; this.trips = []
    let n = 0
    const rings = new Map<string, number>(), ring = (e: LngLat) => { const k = e.join(), i = rings.get(k) ?? 0; rings.set(k, i + 1); return i }
    for (const trip of trips) {
      if (!trip.legs.length) continue
      const path = this.path(trip), G = Math.min(6, Math.max(1, Math.round(trip.people / 110))), end = this.pt(trip.end)
      this.trips.push({ trip, path })
      const total = trip.leaves.reduce((a, x) => a + x[1], 0)
      for (let i = 0; i < G; i++) {
        const dep = total ? quantile(trip.leaves, (total * (i + 0.5)) / G) : path.t0 + (i / G) * SPREAD, big = trip.people > 250
        const kinds: Kind[] = big ? ["cop", "bus", "car", "car", "bus", "car", "cop"] : ["cop", "car", "bus", "car", "cop"]
        const g: Group = { path, dep, arr: dep + path.t1 - path.t0, kinds, tint: kinds.map((_, k) => Math.floor(rnd(n + k * 3.1) * PAINT.length)), seed: n }
        this.groups.push(g)
        for (let k = 0; k < 15 && this.walkers.length < MAX_P; k++, n++) {
          const leave = dep - BOARD + rnd(n) * 3
          this.walkers.push({ home: this.pt(trip.homes[Math.floor(rnd(n + 0.5) * trip.homes.length)] ?? trip.legs[0].c[0]), g, slot: 1 + Math.floor(rnd(n + 0.2) * (kinds.length - 2)), out: Math.max(0.2, leave), board: dep - 0.3 - rnd(n + 0.9), end, ring: ring(trip.end), seed: rnd(n + 0.7), lift: null, pick: null, eta: null })
        }
      }
    }
    for (const lift of lifts) {
      const pick = this.pt(lift.from), end = this.pt(lift.to)
      for (let k = 0; k < Math.min(12, lift.people) && this.walkers.length < MAX_P; k++, n++) this.walkers.push({ home: this.pt(lift.homes[Math.floor(rnd(n) * lift.homes.length)] ?? lift.from), g: null, slot: 0, out: Math.max(0.2, lift.t0 - BOARD + rnd(n + 0.3) * 3), board: lift.t0 - 0.2, end, ring: ring(lift.to), seed: rnd(n + 0.7), lift, pick, eta: null })
    }
    for (const s of stays) for (let k = 0; k < 18 && s.homes.length && this.walkers.length < MAX_P; k++, n++) {
      const home = this.pt(s.homes[Math.floor(rnd(n) * s.homes.length)])
      this.walkers.push({ home, g: null, slot: 0, out: Infinity, board: Infinity, end: home, ring: 0, seed: rnd(n + 0.7), lift: null, pick: null, eta: s.eta })
    }
  }
  /** true while someone is walking, driving or arriving */
  busy(t: number) { return this.groups.some((g) => t > g.dep - BOARD - 1 && t < g.arr + 4) }

  /** place everyone at minute t; mpp = metres per screen pixel */
  update(t: number, now: number, mpp: number, dpr: number) {
    // smaller on screen from far away, so a whole town stays readable; full size once you come close
    const near = Math.min(1, Math.max(0, (4.6 - mpp) / 2.8)), k = Math.max(0.5, mpp * (0.5 + 0.6 * near + 0.5 * Math.min(1, Math.max(0, (1.6 - mpp) / 0.9)))), tmp = { x: 0, y: 0, z: 0, a: 0 }
    for (let i = 0; i < Math.min(24, this.pts.length); i++) { const p = this.pts[(this.turn = (this.turn + 1) % this.pts.length)]; p.z = this.elev(p.at) ?? p.z }
    const put = (o: THREE.InstancedMesh, x: number, y: number, z: number, a: number, s: number, c?: THREE.Color) => {
      if (o.count >= o.instanceMatrix.count) return
      this.m.compose(this.v.set(x, y, z), this.q.setFromAxisAngle(this.up, a), this.s.setScalar(s)); o.setMatrixAt(o.count, this.m); if (c) o.setColorAt(o.count, c); o.count++
    }
    const all = [this.folk, this.cars.car, this.cars.bus, this.cars.cop, this.cones, this.rings]
    for (const o of all) o.count = 0
    const lp = this.lamps.geometry.attributes.position as THREE.BufferAttribute, lt = this.lamps.geometry.attributes.tint as THREE.BufferAttribute, ls = this.lamps.geometry.attributes.size as THREE.BufferAttribute
    let L = 0
    const lamp = (x: number, y: number, z: number, r: number, g: number, b: number, s: number) => { if (L < ls.count) { lp.setXYZ(L, x, y, z); lt.setXYZ(L, r, g, b); ls.setX(L++, s * dpr * (0.5 + 0.7 * near)) } }
    const beat = Math.floor(now / 170) % 4

    for (const g of this.groups) {
      const from = g.dep - BOARD, gone = g.arr + 3
      if (t < from || t > gone) continue
      const D = this.dist(g.path, g.path.t0 + t - g.dep), size = Math.min(1, (t - from) / 1.2) * Math.min(1, (gone - t) / 1.2) * k
      let ahead = g.kinds.reduce((a, c) => a + LEN[c], 0) * k
      g.kinds.forEach((kind, i) => {
        ahead -= LEN[kind] * k
        const p = this.at(g.path, D + ahead, tmp), cs = Math.cos(p.a), sn = Math.sin(p.a), side = -2.6 * k // keep to the right
        const x = p.x - sn * side, y = p.y + cs * side, z = p.z + 1.2 * k
        put(this.cars[kind], x, y, z, p.a, size, kind === "car" ? PAINT[g.tint[i]] : WHITE)
        put(this.cones, x, y, z, p.a, size)
        const nose = (kind === "bus" ? 14 : 7.5) * size
        lamp(x + cs * nose, y + sn * nose, z + 3 * k, 1, 0.86, 0.6, 9); lamp(x - cs * nose, y - sn * nose, z + 3 * k, 1, 0.12, 0.05, 7)
        if (kind === "cop") { const red = beat < 2; if (beat % 2 === 0) lamp(x, y, z + 8 * k, red ? 1 : 0.15, 0.12, red ? 0.1 : 1, 46); else lamp(x, y, z + 8 * k, red ? 0.6 : 0.1, 0.08, red ? 0.1 : 0.7, 20) }
      })
      const u = (t - g.arr) / 3
      if (u > 0 && u < 1) { const e = g.path.p[g.path.p.length - 1]; put(this.rings, e.x, e.y, e.z + 3 * k, 0, (10 + 60 * u) * k, new THREE.Color(SAFE).multiplyScalar(1 - u)) }
    }

    for (const w of this.walkers) {
      let x = w.home.x + (w.seed - 0.5) * 14 * k, y = w.home.y - 5 * k, z = w.home.z, a = w.seed * 6.28, c = WAIT, step = 0
      const arr = w.g ? w.g.arr : w.lift ? w.lift.t1 : Infinity
      if (t >= w.out && t < arr) {
        if (t >= w.board) continue // aboard
        let bx: number, by: number, bz: number
        if (w.g) {
          const g = w.g; let d = 0; for (let i = g.kinds.length - 1; i > w.slot; i--) d += LEN[g.kinds[i]] * k
          const p = this.at(g.path, d, tmp); bx = p.x; by = p.y; bz = p.z
        } else { bx = w.pick!.x; by = w.pick!.y; bz = w.pick!.z }
        const u = (t - w.out) / Math.max(0.1, w.board - w.out)
        a = Math.atan2(by - y, bx - x); x += (bx - x) * u; y += (by - y) * u; z += (bz - z) * u; c = WALK; step = 1
      } else if (t >= arr) {
        const u = Math.min(1, (t - arr - w.seed) / 4); if (u < 0) continue
        const r = (9 + 4.2 * Math.sqrt(w.ring)) * k, th = w.ring * 2.39996
        const off = w.g ? w.g.path.p[w.g.path.p.length - 1] : w.end, tx = w.end.x + Math.cos(th) * r, ty = w.end.y + Math.sin(th) * r // from the kerb to the shelter
        x = off.x + (tx - off.x) * u; y = off.y + (ty - off.y) * u; z = off.z + (w.end.z - off.z) * u; a = Math.atan2(ty - off.y, tx - off.x); c = SAFE; step = u < 1 ? 1 : 0
      } else if (w.eta != null && t >= w.eta) c = LOST
      put(this.folk, x, y, z + 0.6 * k + step * Math.abs(Math.sin(now / 95 + w.seed * 9)) * 1.6 * k, a, k * (c === SAFE ? 0.85 : 1), c)
    }
    for (const o of all) { o.instanceMatrix.needsUpdate = true; if (o.instanceColor) o.instanceColor.needsUpdate = true }
    this.lamps.geometry.setDrawRange(0, L); lp.needsUpdate = lt.needsUpdate = ls.needsUpdate = true
  }

  /** the convoy to ride with: this area's first one */
  lead(zone: string | null) {
    const e = this.trips.find((x) => x.trip.zone === zone) ?? this.trips[0]; if (!e) return null
    const g = this.groups.find((x) => x.path === e.path)!, tmp = { x: 0, y: 0, z: 0, a: 0 }
    return {
      zone: e.trip.zone, people: e.trip.people, from: Math.max(0, g.dep - BOARD + 1), dep: g.dep, arr: g.arr, len: e.path.len,
      /** place and compass heading of the convoy at minute t, looking `far` metres along the road */
      look: (t: number, far: number) => {
        const u = Math.min(1, Math.max(0, (t - g.arr) / 4)), [sx, sy] = toXY(this.f, e.trip.end) // on arrival, walk with them to the shelter
        const d = this.dist(e.path, e.path.t0 + t - g.dep), here = { ...this.at(e.path, d + 60, tmp) }, next = this.at(e.path, d + 60 + far, tmp), back = d + 60 + far > e.path.len
        const ref = back ? { ...this.at(e.path, e.path.len - far, tmp) } : here, to = back ? { ...this.at(e.path, e.path.len, tmp) } : next
        return { x: here.x + (sx - here.x) * u, y: here.y + (sy - here.y) * u, bearing: (Math.atan2(to.x - ref.x, to.y - ref.y) * 180) / Math.PI }
      },
    }
  }
}
