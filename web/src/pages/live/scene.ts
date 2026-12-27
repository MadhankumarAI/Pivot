import * as maplibregl from "maplibre-gl"
import type { GeoJSONSource, Map as MLMap, StyleSpecification } from "maplibre-gl"
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url"
import "maplibre-gl/dist/maplibre-gl.css"
import type { Feature, FeatureCollection } from "geojson"
import type { World } from "@/lib/api"
import { AirLayer } from "./air"
import type { Lift, Trip } from "./crowd"
import { arrivalField, FirePainter, frameOf, sample, type Frame } from "./fire"
import type { Council, Explored, Geo, LiveSim, LngLat, Tick } from "./types"

maplibregl.setWorkerUrl(workerUrl)

const FC = (features: Feature[] = []): FeatureCollection => ({ type: "FeatureCollection", features })
const line = (coordinates: LngLat[], properties: Record<string, unknown> = {}): Feature => ({ type: "Feature", properties, geometry: { type: "LineString", coordinates } })
const isBlocked = (s: string) => s === "blocked" || s === "closed"

function style(geo: Geo, f: Frame): StyleSpecification {
  const box: [number, number, number, number] = [f.w - 0.35, f.s - 0.28, f.e + 0.35, f.n + 0.28]
  const src = location.origin + "/api/tiles"
  return {
    version: 8,
    sources: {
      img: { type: "raster", tiles: [`${src}/imagery/{z}/{x}/{y}`], tileSize: 256, maxzoom: geo.imagery.maxzoom, bounds: box, attribution: geo.imagery.attribution },
      dem: { type: "raster-dem", tiles: [`${src}/terrain/{z}/{x}/{y}`], tileSize: 256, maxzoom: 13, encoding: "terrarium", bounds: box },
      dem2: { type: "raster-dem", tiles: [`${src}/terrain/{z}/{x}/{y}`], tileSize: 256, maxzoom: 12, encoding: "terrarium", bounds: box },
      streets: { type: "geojson", data: geo.streets },
      buildings: { type: "geojson", data: geo.buildings, generateId: true },
    },
    layers: [
      { id: "bg", type: "background", paint: { "background-color": "#0a0806" } },
      { id: "img", type: "raster", source: "img", paint: { "raster-saturation": -0.42, "raster-brightness-max": 0.78, "raster-contrast": 0.2, "raster-hue-rotate": -8, "raster-fade-duration": 200 } },
      { id: "shade", type: "hillshade", source: "dem2", paint: { "hillshade-shadow-color": "#050302", "hillshade-highlight-color": "#e8b98a", "hillshade-accent-color": "#1a100a", "hillshade-exaggeration": 0.42 } },
      { id: "st-minor", type: "line", source: "streets", filter: ["==", ["get", "cls"], "minor"], paint: { "line-color": "#d8c8ac", "line-opacity": 0.26, "line-width": ["interpolate", ["linear"], ["zoom"], 12, 0.4, 16, 2.4] } },
      { id: "st-mid", type: "line", source: "streets", filter: ["==", ["get", "cls"], "mid"], paint: { "line-color": "#ead9ba", "line-opacity": 0.45, "line-width": ["interpolate", ["linear"], ["zoom"], 12, 0.9, 16, 4] } },
      { id: "st-major", type: "line", source: "streets", filter: ["==", ["get", "cls"], "major"], paint: { "line-color": "#ffe9c4", "line-opacity": 0.7, "line-width": ["interpolate", ["linear"], ["zoom"], 12, 1.5, 16, 6] } },
    ],
    sky: { "sky-color": "#0b0706", "horizon-color": "#4a2212", "fog-color": "#160c08", "sky-horizon-blend": 0.7, "horizon-fog-blend": 0.7, "fog-ground-blend": 0.55, "atmosphere-blend": 0 },
    light: { anchor: "map", color: "#ffd9a8", intensity: 0.35, position: [1.4, 250, 50] },
  } as StyleSpecification
}

export type Pad = { left?: number; right?: number; top?: number }

export class Scene {
  map: MLMap
  frame: Frame
  air: AirLayer
  ready: Promise<void>
  onRoad: ((id: string) => void) | null = null
  private fire: FirePainter | null = null
  private sim: LiveSim | null = null
  private lastZoom = 0
  private ride: { c: NonNullable<ReturnType<AirLayer["crowd"]["lead"]>>; b: number } | null = null
  onLeaveRide: (() => void) | null = null
  private bfire: { id: number; a: number }[] = []
  private bstate = new Uint8Array(0)
  private bi = 0
  private lastPaint = 0
  private lastT = -1
  private pops = new Map<string, number>()
  private marks: maplibregl.Marker[] = []
  private hoverMark: string | null = null
  private tidy = 0
  private airTags: maplibregl.Marker[] = []
  private tip = document.createElement("div")
  private dead = false
  private roadById: Map<string, World["roads"][number]>

  geo: Geo
  world: World
  private el: HTMLElement
  private pad: Pad = {}

  constructor(el: HTMLElement, geo: Geo, world: World, opts: { interactive?: boolean; labels?: boolean; pad?: Pad } = {}) {
    this.geo = geo; this.world = world; this.el = el; this.pad = opts.pad ?? {}
    this.frame = frameOf(geo)
    this.air = new AirLayer(this.frame)
    const from = ((world.weather.wind_dir_deg ?? 270) * Math.PI) / 180
    this.air.wind = [-Math.sin(from), -Math.cos(from)]
    this.roadById = new Map(world.roads.map((r) => [r.id, r]))
    world.zones.forEach((z) => this.pops.set(z.id, z.pop))
    this.map = new maplibregl.Map({
      container: el, style: style(geo, this.frame), ...(({ padding: _p, ...c }) => c)(this.home()), maxPitch: 75, minZoom: 11, maxZoom: 17,
      attributionControl: false, interactive: opts.interactive ?? true, pixelRatio: Math.min(devicePixelRatio, 1.25),
      fadeDuration: 0, maxTileCacheSize: 120, canvasContextAttributes: { antialias: true, powerPreference: "high-performance" },
    })
    this.ready = new Promise((ok) => this.map.once("load", () => { if (!this.dead) this.build(opts.labels ?? true); ok() }))
  }

  /** resting camera: north up, tilted, as close as possible with every area inside the free part of the screen */
  home(pad: Pad = this.pad) {
    this.pad = pad
    const W = this.el.clientWidth || 1440, H = this.el.clientHeight || 800
    const P = { left: pad.left ?? 24, right: pad.right ?? 24, top: pad.top ?? 100, bottom: 110 }
    const fw = W - P.left - P.right, fh = H - P.top - P.bottom
    const pitch = 58, D = 1.5 * H, sin = Math.sin((pitch * Math.PI) / 180), cos = Math.cos((pitch * Math.PI) / 180)
    const my = (lat: number) => 0.5 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / (2 * Math.PI), mx = (lon: number) => lon / 360 + 0.5
    const pts = this.geo.zones.map((z) => [mx(z.lon), my(z.lat)])
    let cx = (Math.min(...pts.map((p) => p[0])) + Math.max(...pts.map((p) => p[0]))) / 2, cy = (Math.min(...pts.map((p) => p[1])) + Math.max(...pts.map((p) => p[1]))) / 2
    let zoom = 14.3
    for (; zoom > 11; zoom -= 0.05) {
      const S = 512 * 2 ** zoom
      let box = [0, 0, 0, 0]
      for (let k = 0; k < 6; k++) {
        const q = pts.map(([x, y]) => { const north = (cy - y) * S, d = D / Math.max(D * 0.3, D + north * sin); return [(x - cx) * S * d, -north * cos * d] })
        // names sit to the right of their point, columns above it
        box = [Math.min(...q.map((p) => p[0])) - 20, Math.max(...q.map((p) => p[0])) + 130, Math.min(...q.map((p) => p[1])) - 60, Math.max(...q.map((p) => p[1])) + 20]
        cx += (box[0] + box[1]) / 2 / S; cy += (box[2] + box[3]) / 2 / S / cos
      }
      if (box[1] - box[0] <= fw && box[3] - box[2] <= fh) break
    }
    const lat = (Math.atan(Math.sinh(Math.PI * (1 - 2 * cy))) * 180) / Math.PI
    return { center: [(cx - 0.5) * 360, lat] as LngLat, zoom, pitch, bearing: 0, padding: P }
  }

  private build(labels: boolean) {
    this.map.jumpTo(this.home())
    const m = this.map, { geo, world, frame: f } = this
    m.setTerrain({ source: "dem", exaggeration: 1.35 })
    const blank = document.createElement("canvas"); blank.width = blank.height = 2
    m.addSource("links", { type: "geojson", data: this.linkData([]), promoteId: "id" })
    m.addSource("routes", { type: "geojson", data: FC(), lineMetrics: true })
    m.addSource("loose", { type: "geojson", data: FC() }) // links the simulator has but no mapped street explains
    m.addLayer({ id: "link-bad", type: "line", source: "links", filter: ["get", "blocked"], layout: { "line-cap": "round" }, paint: { "line-color": "#ff4a3a", "line-width": 4, "line-dasharray": [1, 1.6] } })
    m.addLayer({ id: "link-hover", type: "line", source: "links", filter: ["==", ["get", "id"], ""], layout: { "line-cap": "round" }, paint: { "line-color": "#ff4a3a", "line-width": 12, "line-opacity": 0.75, "line-blur": 3 } })
    m.addLayer({ id: "route-glow", type: "line", source: "routes", layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": ["get", "c"], "line-width": 18, "line-blur": 15, "line-opacity": ["interpolate", ["linear"], ["zoom"], 13.6, 0.5, 15, 0.16] } })
    m.addLayer({ id: "route", type: "line", source: "routes", layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": ["get", "c"], "line-width": 4, "line-opacity": ["interpolate", ["linear"], ["zoom"], 13.6, 0.85, 15, 0.4] } })
    m.addLayer({ id: "load", type: "line", source: "links", filter: ["==", ["get", "id"], ""], layout: { "line-cap": "round", "line-join": "round" }, paint: { "line-color": ["interpolate", ["linear"], ["coalesce", ["feature-state", "load"], 0], 0, "#43ffa8", 0.45, "#d8f06a", 0.7, "#ffb53d", 1, "#ff4a3a"], "line-width": ["interpolate", ["linear"], ["coalesce", ["feature-state", "load"], 0], 0, 4, 1, 11], "line-opacity": ["interpolate", ["linear"], ["zoom"], 13.6, 0.9, 15, 0.5] } })
    m.addLayer({ id: "route-loose", type: "line", source: "loose", paint: { "line-color": ["get", "c"], "line-width": 2.5, "line-dasharray": [2, 2.4] } })
    m.addLayer({
      id: "bld", type: "fill-extrusion", source: "buildings", minzoom: 11.5,
      paint: {
        "fill-extrusion-color": ["match", ["coalesce", ["feature-state", "s"], 0], 1, "#ff7a2a", 2, "#1c1311", "#cfbf9f"],
        "fill-extrusion-height": ["*", ["get", "h"], 1.7], "fill-extrusion-opacity": 0.92, "fill-extrusion-vertical-gradient": true,
      },
    })
    m.addLayer({ id: "link-hit", type: "line", source: "links", paint: { "line-color": "#000", "line-width": 26, "line-opacity": 0.001 } })
    m.addLayer(this.air)

    const at = new Map(geo.zones.map((z) => [z.id, [z.lon, z.lat] as LngLat]))
    this.air.setPlaces(world.zones.map((z) => ({ id: z.id, at: at.get(z.id)!, pop: z.pop })), geo.shelters.map((s) => [s.lon, s.lat]))
    m.once("idle", () => { if (!this.dead) { this.air.settle(); m.triggerRepaint() } })

    if (labels) {
      const big = [...world.zones].sort((a, b) => b.pop - a.pop).slice(0, 4).map((z) => z.id)
      const seen = new Set<string>()
      for (const z of world.zones) {
        const threatened = z.eta != null && z.eta < world.params.horizon_min
        if (!threatened && !big.includes(z.id)) continue
        const nm = z.name
        if (seen.has(nm) && !threatened) continue
        seen.add(nm)
        this.mark(at.get(z.id)!, `lv-tag${threatened ? " hot" : ""}`, `<b>${esc(z.name)}</b><i>${z.pop.toLocaleString("en-US")} people</i>`)
      }
    }
    this.tip.className = "lv-tip"; this.el.appendChild(this.tip)
    m.on("move", () => { if (performance.now() - this.tidy > (this.ride ? 350 : 120)) this.declutter() }); m.on("idle", () => this.declutter())
    for (const ev of ["dragstart", "wheel", "rotatestart", "pitchstart"] as const) m.on(ev as "dragstart", (e) => { if ((e as { originalEvent?: unknown }).originalEvent) this.leaveRide() })
    m.on("mousemove", (e) => {
      if (!this.onRoad) return
      const id = this.pick(e.point)
      if (id !== this.hoverMark) { this.hoverMark = id; m.setFilter("link-hover", ["==", ["get", "id"], id ?? ""]); m.getCanvas().style.cursor = id ? "crosshair" : "" }
      this.tip.textContent = id ? this.roadText?.(id) ?? this.roadById.get(id)?.name ?? "Unnamed road" : ""; this.tip.style.transform = `translate(${e.point.x + 16}px,${e.point.y + 14}px)`
    })
    m.on("click", (e) => { const id = this.onRoad && this.pick(e.point); if (id) this.onRoad!(id) })
  }

  private pick(p: maplibregl.Point): string | null {
    const hit = this.map.queryRenderedFeatures([[p.x - 6, p.y - 6], [p.x + 6, p.y + 6]], { layers: ["link-hit"] })
    return (hit.find((h) => !h.properties.blocked)?.properties.id as string) ?? null
  }
  /** names never sit on top of each other: try right of the point, then left, then hide. Threatened areas choose first. */
  private declutter() {
    this.tidy = performance.now()
    const put: number[][] = []
    const hit = (b: number[]) => put.some((p) => b[0] < p[2] && b[2] > p[0] && b[1] < p[3] && b[3] > p[1])
    const all = this.marks.map((k) => ({ el: k.getElement(), p: this.map.project(k.getLngLat()) })).sort((a, b) => +/hot|sky/.test(b.el.className) - +/hot|sky/.test(a.el.className))
    for (const { el, p } of all) {
      const w = el.offsetWidth, h = el.offsetHeight, right = [p.x + 10, p.y - 8 - h, p.x + 10 + w, p.y - 8], left = [p.x - 10 - w, right[1], p.x - 10, right[3]], low = [right[0], p.y + 10, right[2], p.y + 10 + h]
      const side = !hit(right) ? right : !hit(left) ? left : !hit(low) ? low : null
      el.classList.toggle("flip", side === left); el.classList.toggle("low", side === low); el.classList.toggle("off", !side)
      if (side) put.push(side)
    }
  }
  private mark(at: LngLat, cls: string, html: string) {
    const el = document.createElement("div"); el.className = cls; el.innerHTML = `<div>${html}</div>`
    this.marks.push(new maplibregl.Marker({ element: el, anchor: "bottom-left", offset: [10, -8] }).setLngLat(at).addTo(this.map))
  }
  private loadStep = -1
  private closed: string[] = []
  /** a closed road, minus any stretch of street that a road in use also runs along, so red never lies under green */
  private redParts(id: string, used: Set<string>): LngLat[][] {
    const c = this.geo.links[id].coords, runs: LngLat[][] = []; let run: LngLat[] = []
    for (let i = 1; i < c.length; i++) {
      if (used.has(`${c[i - 1]}|${c[i]}`)) { if (run.length > 1) runs.push(run); run = [] } else { if (!run.length) run.push(c[i - 1]); run.push(c[i]) }
    }
    if (run.length > 1) runs.push(run)
    return runs
  }
  private linkData(extra: string[]) {
    this.closed = extra
    const used = new Set<string>()
    for (const c of this.sim?.cohorts ?? []) for (const l of c.legs) if (l.road) { const g = this.geo.links[l.road]?.coords ?? []; for (let i = 1; i < g.length; i++) { used.add(`${g[i - 1]}|${g[i]}`); used.add(`${g[i]}|${g[i - 1]}`) } }
    return FC(this.world.roads.filter((r) => this.geo.links[r.id]).map((r) => { const blocked = isBlocked(r.status) || extra.includes(r.id); return blocked ? ({ type: "Feature", properties: { id: r.id, blocked }, geometry: { type: "MultiLineString", coordinates: this.redParts(r.id, used) } } as Feature) : line(this.geo.links[r.id].coords, { id: r.id, blocked }) }))
  }
  /** colour each road in use by how full it is now: share of the vehicles it can let in */
  private paintLoad(t: number) {
    const tr = this.sim?.traffic, step = Math.ceil(t / 5); if (!tr || step === this.loadStep) return
    this.loadStep = step // the simulator moves in 5-minute steps, so the colours only change then
    for (const id in tr) { const s = tr[id].steps.find((x) => t > x[0] - 5 && t <= x[0]); this.map.setFeatureState({ source: "links", id }, { load: s && s[3] ? Math.min(1, s[1] / s[3]) : 0 }) }
  }
  setBlocked(ids: string[]) { (this.map.getSource("links") as GeoJSONSource | undefined)?.setData(this.linkData(ids)); this.map.setFilter("link-hover", ["==", ["get", "id"], ""]); this.hoverMark = null }
  roadText: ((id: string) => string) | null = null
  armRoads(cb: ((id: string) => void) | null, close = false) { this.onRoad = cb; this.map.setPaintProperty("link-hover", "line-color", close ? "#ff4a3a" : "#fff3d6"); if (!cb) { this.tip.textContent = ""; this.map.setFilter("link-hover", ["==", ["get", "id"], ""]); this.map.getCanvas().style.cursor = "" } }
  flashRoad(id: string | null) { this.map.setFilter("link-hover", ["==", ["get", "id"], id ?? ""]) }

  private leg(road: string | null, from: string, to: string): LngLat[] {
    const l = road ? this.geo.links[road] : null
    if (!l) { const z = (i: string) => { const q = this.geo.zones.find((x) => x.id === i)!; return [q.lon, q.lat] as LngLat }; return [z(from), z(to)] }
    return this.roadById.get(road!)?.from === from ? l.coords : [...l.coords].reverse()
  }

  /** load one simulated outcome (fire, convoys, helicopters) */
  setOutcome(sim: LiveSim, color = "#43ffa8", showRoutes = true) {
    this.sim = sim
    const field = arrivalField(this.geo, this.world, sim, this.frame), m = this.map, f = this.frame
    if (!this.fire) {
      this.fire = new FirePainter(field)
      this.fire.paint(0, 0)
      m.addSource("fire", { type: "canvas", canvas: this.fire.canvas, animate: false, coordinates: [[f.w, f.n], [f.e, f.n], [f.e, f.s], [f.w, f.s]] } as maplibregl.CanvasSourceSpecification)
      m.addLayer({ id: "fire", type: "raster", source: "fire", paint: { "raster-fade-duration": 0, "raster-opacity": 0.97 } }, "link-bad")
    } else this.fire.field = field
    const n = this.geo.buildings.features.length
    this.bfire = this.geo.buildings.features.map((b, id) => ({ id, a: sample(field, f, b.geometry.coordinates[0][0] as LngLat) })).filter((b) => b.a < sim.horizon_min + 30).sort((a, b) => a.a - b.a)
    if (m.getSource("buildings")) m.removeFeatureState({ source: "buildings" })
    this.bstate = new Uint8Array(n); this.bi = 0

    const trips: Trip[] = []
    const feats: Feature[] = [], loose: Feature[] = []
    for (const c of sim.cohorts) {
      const segs = c.legs.map((l) => { return { c: this.leg(l.road, l.from, l.to), t0: l.t0, t1: l.t1 } })
      if (!segs.length) continue
      const all = segs.flatMap((s) => s.c)
      let part: LngLat[] = []
      const flush = () => { if (part.length) feats.push(line(part, { c: color })); part = [] }
      c.legs.forEach((l, i) => { if (l.road && this.geo.links[l.road]?.snapped) part.push(...segs[i].c); else { flush(); loose.push(line(segs[i].c, { c: color })) } })
      flush()
      const h = this.geo.shelters.find((x) => x.id === c.shelter)
      trips.push({ zone: c.zone, people: c.people, start: c.start, legs: segs, end: h ? [h.lon, h.lat] : all[all.length - 1], homes: this.homes(c.zone), leaves: sim.departures?.[c.zone] ?? [] })
    }
    ;(m.getSource("routes") as GeoJSONSource).setData(FC(showRoutes ? feats : []))
    ;(m.getSource("loose") as GeoJSONSource).setData(FC(showRoutes ? loose : []))
    this.air.hideHelis()
    const at = (l: { id: string; lon: number; lat: number }[], id: string) => { const q = l.find((x) => x.id === id); return q ? ([q.lon, q.lat] as LngLat) : null }
    this.airTags.forEach((x) => { x.remove(); this.marks.splice(this.marks.indexOf(x), 1) }); this.airTags = []
    const lanes: [LngLat, LngLat][] = []
    for (const a of sim.airlifts ?? []) {
      const p = at(this.geo.zones, a.zone), q = at(this.geo.shelters, a.shelter); if (!p || !q || !a.sorties.length) continue
      lanes.push([p, q])
      this.mark([(p[0] + q[0]) / 2, (p[1] + q[1]) / 2], "lv-tag sky", `<b>Helicopter</b><i>${Math.round(a.sorties.reduce((n, s) => n + s.people, 0))} flown out</i>`)
      this.airTags.push(this.marks[this.marks.length - 1])
    }
    const lifts: Lift[] = (sim.airlifts ?? []).flatMap((a) => { const p = at(this.geo.zones, a.zone), q = at(this.geo.shelters, a.shelter); return p && q ? a.sorties.map((x) => ({ from: p, to: q, t0: x.t0, t1: x.t1, people: x.people, homes: this.homes(a.zone) })) : [] })
    const moving = new Set(sim.cohorts.map((c) => c.zone))
    this.air.crowd.set(trips, this.world.zones.filter((z) => !moving.has(z.id) && (sim.fire_eta_min[z.id] ?? 1e9) < sim.horizon_min).map((z) => ({ zone: z.id, homes: this.homes(z.id), eta: sim.fire_eta_min[z.id] ?? null })), lifts)
    this.leaveRide(); this.crowdAt(0, performance.now())
    m.setFilter("load", ["in", ["get", "id"], ["literal", showRoutes ? Object.keys(sim.traffic ?? {}).filter((r) => this.geo.links[r]?.snapped) : []]])
    this.air.setLanes(lanes); this.showAir(showRoutes)
    ;(m.getSource("links") as GeoJSONSource).setData(this.linkData(this.closed))
    this.lastT = -1; this.lastPaint = 0; this.loadStep = -1
  }
  drawRoutes(u: number) {
    const c = "#43ffa8"
    this.map.setPaintProperty("route", "line-gradient", u >= 1 ? undefined : ["step", ["line-progress"], c, Math.max(0.001, u), "rgba(0,0,0,0)"])
    this.map.setPaintProperty("route-glow", "line-gradient", u >= 1 ? undefined : ["step", ["line-progress"], c, Math.max(0.001, u), "rgba(0,0,0,0)"])
  }
  private showAir(on: boolean) { this.air.showLanes(on); this.airTags.forEach((x) => { x.getElement().style.display = on ? "" : "none" }); this.declutter() }
  /** real building positions in an area, the ones closest to its centre */
  private homes(zone: string): LngLat[] {
    const z = this.geo.zones.find((q) => q.id === zone)!, k = Math.cos((z.lat * Math.PI) / 180)
    return this.geo.buildings.features.filter((b) => b.properties.zone === zone).map((b) => b.geometry.coordinates[0][0] as LngLat).map((c) => ({ c, d: Math.hypot((c[0] - z.lon) * k, c[1] - z.lat) })).sort((a, b) => a.d - b.d).slice(0, 60).map((x) => x.c)
  }
  private mpp() { return (78271.5 * Math.cos((this.frame.lat0 * Math.PI) / 180)) / 2 ** this.map.getZoom() }
  private crowdAt(t: number, now: number) { this.lastZoom = this.map.getZoom(); this.air.crowd.update(t, now, this.mpp(), this.map.getPixelRatio()) }
  /** are people on the move at minute t? */
  moving(t: number) { return this.air.crowd.busy(t) }

  /** travel with one area's first convoy; the viewer starts and stops this */
  startRide(zone: string | null) { const c = this.air.crowd.lead(zone); if (c) this.ride = { c, b: this.map.getBearing() }; return c }
  leaveRide() { if (this.ride) { this.ride = null; this.onLeaveRide?.() } }
  /** simulated minutes per second while riding: quick through boarding, then a steady road speed */
  rideRate(t: number) { const r = this.ride; return r ? (t < r.c.dep ? 1 : t < r.c.arr ? (r.c.arr - r.c.dep) / Math.min(45, Math.max(14, r.c.len / 150)) : 0.8) : null }
  follow(t: number, dt: number) {
    const r = this.ride; if (!r || dt <= 0) return
    const m = this.map, p = r.c.look(t, 260), k = 1 - Math.exp(-dt * 1.9), f = this.frame
    const lon = f.lon0 + (p.x / f.half) * ((f.e - f.w) / 2), lat = f.lat0 + (p.y / f.half) * ((f.n - f.s) / 2)
    r.b += ((((p.bearing - r.b) % 360) + 540) % 360 - 180) * (1 - Math.exp(-dt * 1.1))
    const c = m.getCenter(), pad = m.getPadding(), e = (a: number, b: number, q = k) => a + (b - a) * q, far = Math.min(1, 1 - Math.exp(-dt * 3.2))
    m.jumpTo({ center: [e(c.lng, lon, far), e(c.lat, lat, far)], zoom: e(m.getZoom(), 16.75), pitch: e(m.getPitch(), 63), bearing: r.b, padding: { top: e(pad.top ?? 0, 160), bottom: e(pad.bottom ?? 0, 0), left: e(pad.left ?? 0, 0), right: e(pad.right ?? 0, 0) } })
    if (t > r.c.arr + 5) this.leaveRide()
  }
  /** is a helicopter flying at minute t? (playback slows down so it can be seen) */
  flying(t: number) { return !!this.sim?.airlifts?.some((a) => a.sorties.length && t > a.sorties[0].t0 - 4 && t < a.sorties[a.sorties.length - 1].t1 + 1) }
  showRoutes(on: boolean) { this.showAir(on); for (const l of ["route", "route-glow", "route-loose", "load"]) this.map.setLayoutProperty(l, "visibility", on ? "visible" : "none") }

  /** draw the world at simulated minute t; dt = real seconds since last frame (0 when paused or scrubbing) */
  frameAt(t: number, dt: number, now: number) {
    const { sim, fire, map: m } = this
    if (!sim || !fire || this.dead) return
    const jumped = this.lastT < 0 || Math.abs(t - this.lastT) > 6 || t < this.lastT
    if (dt > 0 || jumped || Math.abs(m.getZoom() - this.lastZoom) > 0.03) this.crowdAt(t, now)
    this.follow(t, dt)
    if (dt === 0 && !jumped && t === this.lastT) return
    if (now - this.lastPaint > (this.ride ? 260 : 75) || jumped) {
      this.lastPaint = now
      fire.paint(t, now / 1000)
      const src = m.getSource("fire") as maplibregl.CanvasSource
      src.play(); src.pause()
      if (t < this.lastT) { m.removeFeatureState({ source: "buildings" }); this.bstate.fill(0); this.bi = 0 }
      for (let i = this.bi; i < this.bfire.length; i++) {
        const b = this.bfire[i], s = t < b.a ? 0 : t < b.a + 38 ? 1 : 2
        if (s === 0) break
        if (this.bstate[b.id] !== s) { this.bstate[b.id] = s; m.setFeatureState({ source: "buildings", id: b.id }, { s }) }
        if (s === 2 && i === this.bi) this.bi++
      }
      this.paintLoad(t)
      for (const z of this.world.zones) {
        const eta = sim.fire_eta_min[z.id], c = sim.cohorts.find((x) => x.zone === z.id)
        const burned = eta != null && t >= eta
        const left = c ? Math.min(1, Math.max(0, (t - c.start) / 45)) : 0
        if (burned) this.air.setColumn(z.id, Math.max(0.05, 1 - left * 0.85), left > 0.95 ? "#43ffa8" : "#ff3020", left > 0.95 ? 0.15 : 0.95)
        else if (c && t >= c.start) this.air.setColumn(z.id, Math.max(0.06, 1 - left * 0.9), "#43ffa8", 0.6)
        else { const near = z.eta != null && z.eta < sim.horizon_min; this.air.setColumn(z.id, 1, near ? "#ffb53d" : "#efe6d3", near ? 1 : 0.3) }
      }
    }
    const spin = now / 40, big = Math.min(2.2, Math.max(0.13, 2 ** (14.1 - m.getZoom()))) // stays readable when zoomed out
    for (const a of sim.airlifts ?? []) {
      const s = a.sorties.find((q) => t >= q.t0 && t < q.t1), z = this.geo.zones.find((q) => q.id === a.zone), h = this.geo.shelters.find((q) => q.id === a.shelter)
      if (!z || !h || !a.sorties.length) continue
      // loaded flights come from the simulation; the empty flights back fill the time between them
      const k = a.sorties.findIndex((q) => q.t0 > t), next = k < 0 ? null : a.sorties[k], prev = k < 0 ? null : a.sorties[k - 1]
      const from: LngLat = [z.lon, z.lat], to: LngLat = [h.lon, h.lat], id = `${a.zone}-${a.resource}`
      if (s) this.air.setHeli(id, from, to, (t - s.t0) / Math.max(0.1, s.t1 - s.t0), spin, big)
      else if (next && prev) { const u = Math.min(1, (t - prev.t1) / Math.max(0.1, Math.min(prev.t1 - prev.t0, next.t0 - prev.t1))); this.air.setHeli(id, to, from, u, spin, big) }
      else this.air.setHeli(id, from, to, null, spin)
    }
    if (dt > 0) this.air.blow(Math.min(dt, 0.05), fire)
    else if (jumped) { this.air.calm(); for (let i = 0; i < 40; i++) this.air.blow(0.05, fire) }
    this.lastT = t
    m.triggerRepaint()
  }

  addFuture(e: Explored, i: number, lo: number, hi: number) {
    const u = Math.min(1, Math.max(0, (e.casualties - lo) / Math.max(1e-6, hi - lo)))
    const color = u < 0.12 ? "#43ffa8" : u < 0.45 ? "#ffb53d" : "#ff4a3a"
    const zone = (id: string) => { const z = this.geo.zones.find((q) => q.id === id)!; return [z.lon, z.lat] as LngLat }
    const shel = (id: string) => { const s = this.geo.shelters.find((q) => q.id === id); return s ? ([s.lon, s.lat] as LngLat) : null }
    ;[...e.routes, ...(e.airlifts ?? [])].forEach((r, k) => { const b = shel(r.shelter); if (b) this.air.addArc(zone(r.zone), b, color, i * 7 + k, e.accepted ? 1 : 0.7) })
    this.map.triggerRepaint()
  }
  destroy() { this.dead = true; this.marks.forEach((x) => x.remove()); this.tip.remove(); this.map.remove() }
}

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!)

export function tickAt(trace: Tick[], t: number): Tick {
  if (!trace.length) return { t, casualties: 0, safe: 0, moving: 0, stranded: 0, home: 0 }
  let i = 0; while (i < trace.length - 1 && trace[i + 1].t <= t) i++
  return trace[i]
}
/** couple two cameras so both halves of the split always show the same view */
export function couple(a: MLMap, b: MLMap) {
  let busy = false
  const sync = (from: MLMap, to: MLMap) => () => { if (busy) return; busy = true; to.jumpTo({ center: from.getCenter(), zoom: from.getZoom(), pitch: from.getPitch(), bearing: from.getBearing() }); busy = false }
  const f = sync(a, b), g = sync(b, a)
  a.on("move", f); b.on("move", g); f()
  return () => { a.off("move", f); b.off("move", g) }
}
export const blockedFirst = (c: Council) => c.blocked[c.blocked.length - 1] ?? null

const LATIN: Record<string, string> = { "दुगालखोला": "Dugalkhola" } // the one name the map gives only in Devanagari
/** place names as people would say them: capitals, no "II II"; areas that share a name are told apart by where they lie */
export function readable(world: World, geo: Geo): World {
  const base = (n: string) => n.replace(/( II+)+$/, "").replace(/ Subdivision$/, "").replace(/(^|\s)\p{Ll}/gu, (c) => c.toUpperCase())
  const at = new Map(geo.zones.map((z) => [z.id, z])), used = new Set<string>()
  return { ...world, zones: world.zones.map((z) => {
    const b = LATIN[base(z.name)] ?? base(z.name), kin = world.zones.filter((q) => base(q.name) === b)
    let name = b
    if (kin.length > 1) {
      const me = at.get(z.id)!, k = Math.cos((me.lat * Math.PI) / 180), avg = (f: "lon" | "lat") => kin.reduce((s, q) => s + at.get(q.id)![f], 0) / kin.length
      const ang = (Math.atan2((me.lon - avg("lon")) * k, me.lat - avg("lat")) * 180) / Math.PI
      name = `${b} ${["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"][((Math.round(ang / 45) % 8) + 8) % 8]}`
      for (let i = 2; used.has(name); i++) name = `${b} ${i}`
    }
    used.add(name)
    return { ...z, name }
  }) }
}
