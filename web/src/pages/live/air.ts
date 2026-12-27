import * as THREE from "three"
import * as maplibregl from "maplibre-gl"
import type { CustomLayerInterface, Map as MLMap } from "maplibre-gl"
import { N, toXY, type FirePainter, type Frame } from "./fire"
import { Crowd } from "./crowd"
import type { LngLat } from "./types"

/* Everything that stands above the ground: people columns, shelter beams, decision arcs, helicopters, smoke, sparks.
   Local units are metres: x east, y north, z up, origin at the town centre. */

const soft = (inner: string, outer: string) => {
  const c = document.createElement("canvas"); c.width = c.height = 64
  const g = c.getContext("2d")!, r = g.createRadialGradient(32, 32, 0, 32, 32, 32)
  r.addColorStop(0, inner); r.addColorStop(0.45, outer); r.addColorStop(1, "rgba(0,0,0,0)")
  g.fillStyle = r; g.fillRect(0, 0, 64, 64)
  return new THREE.CanvasTexture(c)
}
const beamMat = (color: string, k: number) => new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
  uniforms: { c: { value: new THREE.Color(color) }, k: { value: k } },
  vertexShader: "varying vec2 v; void main(){ v=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }",
  fragmentShader: "uniform vec3 c; uniform float k; varying vec2 v; void main(){ float a=pow(1.-v.y,1.6)*k; gl_FragColor=vec4(c*a,a); }",
})

export type Column = { id: string; at: LngLat; pop: number }
const SMOKE = 340, SPARK = 200, FLAME = 700

export class AirLayer implements CustomLayerInterface {
  id = "air"; type = "custom" as const; renderingMode = "3d" as const
  private map!: MLMap
  private renderer!: THREE.WebGLRenderer
  private scene = new THREE.Scene()
  private cam = new THREE.Camera()
  private local = new THREE.Matrix4()
  private cols = new Map<string, { mesh: THREE.Mesh; mat: THREE.ShaderMaterial; h: number; at: LngLat }>()
  private beams: { mesh: THREE.Mesh; at: LngLat }[] = []
  private arcs = new THREE.Group()
  private helis = new Map<string, THREE.Group>()
  private smoke!: THREE.Points; private spark!: THREE.Points; private flame!: THREE.Points
  private sv = new Float32Array(SMOKE * 5); private kv = new Float32Array(SPARK * 5); private fv = new Float32Array(FLAME * 5)
  private elev = new Map<string, number>()
  wind: [number, number] = [1, 0]
  private f: Frame
  crowd: Crowd
  private calmCols = 1
  constructor(f: Frame) { this.f = f; this.crowd = new Crowd(f, (p) => this.map?.queryTerrainElevation(p) ?? null) }

  onAdd(map: MLMap, gl: WebGLRenderingContext | WebGL2RenderingContext) {
    this.map = map
    this.renderer = new THREE.WebGLRenderer({ canvas: map.getCanvas(), context: gl as WebGL2RenderingContext, antialias: true })
    this.renderer.autoClear = false
    const o = maplibregl.MercatorCoordinate.fromLngLat([this.f.lon0, this.f.lat0], 0)
    const s = o.meterInMercatorCoordinateUnits()
    this.local.makeTranslation(o.x, o.y, o.z).scale(new THREE.Vector3(s, -s, s))
    this.scene.add(this.arcs, this.crowd.root)
    const sun = new THREE.DirectionalLight("#ffe2b8", 2.4); sun.position.set(-1, -1.2, 2); this.scene.add(sun, new THREE.AmbientLight("#ffffff", 0.7))
    const cloud = (n: number, mat: THREE.ShaderMaterial) => {
      const g = new THREE.BufferGeometry()
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3).fill(-1e6), 3))
      g.setAttribute("life", new THREE.BufferAttribute(new Float32Array(n), 1))
      const p = new THREE.Points(g, mat); p.frustumCulled = false; this.scene.add(p); return p
    }
    const pm = (tex: THREE.Texture, size: number, frag: string, add: boolean) => new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: add ? THREE.AdditiveBlending : THREE.NormalBlending,
      uniforms: { m: { value: tex }, s: { value: size }, px: { value: 1 }, g: { value: 1 } },
      vertexShader: "attribute float life; uniform float s; uniform float px; varying float l; void main(){ l=life; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); gl_PointSize=min(190.,s*px*(.35+life)); }",
      fragmentShader: `uniform sampler2D m; uniform float g; varying float l; void main(){ float a=texture2D(m,gl_PointCoord).a; ${frag} }`,
    })
    this.smoke = cloud(SMOKE, pm(soft("rgba(255,255,255,.9)", "rgba(255,255,255,.35)"), 150, "vec3 c=mix(vec3(.95,.38,.12),vec3(.30,.265,.25),smoothstep(0.,.28,l)); gl_FragColor=vec4(c,a*.24*sin(3.14159*min(1.,l)));", false))
    this.flame = cloud(FLAME, pm(soft("rgba(255,255,255,1)", "rgba(255,255,255,.35)"), 34, "vec3 c=mix(vec3(1.,.72,.3),vec3(.95,.2,.03),l); gl_FragColor=vec4(c*a*.75*(1.-l),a*(1.-l))*g;", true))
    this.spark = cloud(SPARK, pm(soft("rgba(255,255,255,1)", "rgba(255,255,255,.4)"), 11, "gl_FragColor=vec4(vec3(1.,.62,.2)*a*(1.-l),a*(1.-l));", true))
  }

  height(p: LngLat): number {
    const k = `${p[0].toFixed(4)},${p[1].toFixed(4)}`
    const c = this.elev.get(k)
    if (c != null) return c
    const h = this.map.queryTerrainElevation(p)
    if (h == null) return 0
    this.elev.set(k, h)
    return h
  }
  /** call when better terrain has loaded */
  settle() {
    this.elev.clear()
    for (const c of this.cols.values()) this.place(c.mesh, c.at)
    for (const b of this.beams) this.place(b.mesh, b.at)
    this.crowd.settle()
  }
  private place(o: THREE.Object3D, at: LngLat, up = 0) { const [x, y] = toXY(this.f, at); o.position.set(x, y, this.height(at) + up) }

  setPlaces(zones: Column[], shelters: LngLat[]) {
    const g = new THREE.CylinderGeometry(1, 1, 1, 20, 1, true); g.rotateX(Math.PI / 2); g.translate(0, 0, 0.5)
    const top = Math.max(...zones.map((z) => z.pop), 1)
    for (const z of zones) {
      const mat = beamMat("#efe6d3", 0.55), mesh = new THREE.Mesh(g, mat), h = 160 + 620 * Math.sqrt(z.pop / top)
      mesh.scale.set(46, 46, h); mesh.frustumCulled = false
      this.place(mesh, z.at); this.scene.add(mesh); this.cols.set(z.id, { mesh, mat, h, at: z.at })
    }
    for (const at of shelters) {
      const mesh = new THREE.Mesh(g, beamMat("#43ffa8", 0.5)); mesh.scale.set(16, 16, 1500); mesh.frustumCulled = false
      this.place(mesh, at); this.scene.add(mesh); this.beams.push({ mesh, at })
    }
  }
  setColumn(id: string, share: number, color: string, k = 0.6) {
    const c = this.cols.get(id); if (!c) return
    c.mesh.scale.z = Math.max(1, c.h * share); (c.mat.uniforms.c.value as THREE.Color).set(color); c.mat.uniforms.k.value = k * this.calmCols
  }

  clearArcs() { for (const o of [...this.arcs.children]) { this.arcs.remove(o); (o as THREE.Line).geometry.dispose(); ((o as THREE.Line).material as THREE.Material).dispose() } }
  addArc(a: LngLat, b: LngLat, color: string, seed: number, opacity = 0.9) {
    const [ax, ay] = toXY(this.f, a), [bx, by] = toXY(this.f, b), za = this.height(a), zb = this.height(b)
    const len = Math.hypot(bx - ax, by - ay) || 1, side = ((seed * 0.618) % 1 - 0.5) * len * 0.5, lift = len * (0.28 + ((seed * 0.379) % 1) * 0.3) + 120
    const nx = -(by - ay) / len, ny = (bx - ax) / len, pts: number[] = []
    for (let i = 0; i <= 36; i++) { const u = i / 36, q = 4 * u * (1 - u); pts.push(ax + (bx - ax) * u + nx * side * q, ay + (by - ay) * u + ny * side * q, za + (zb - za) * u + lift * q) }
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3))
    const l = new THREE.Line(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false, blending: THREE.AdditiveBlending }))
    l.frustumCulled = false; this.arcs.add(l)
  }
  /** fade every arc towards `floor`; returns true while something is still fading */
  fadeArcs(dt: number, floor: number) {
    let live = false
    for (const o of this.arcs.children) { const m = (o as THREE.Line).material as THREE.LineBasicMaterial; if (m.opacity > floor + 0.004) { m.opacity = floor + (m.opacity - floor) * Math.exp(-dt * 1.9); live = true } }
    return live
  }

  setHeli(id: string, a: LngLat, b: LngLat, u: number | null, spin: number, scale = 1) {
    let h = this.helis.get(id)
    if (u == null) { if (h) h.visible = false; return }
    if (!h) {
      h = new THREE.Group()
      // drawn about ten times life size, or it would be a dot at this zoom
      const skin = new THREE.MeshLambertMaterial({ color: "#f4ead6", emissive: "#5a4a34" }), trim = new THREE.MeshLambertMaterial({ color: "#ff5a1f", emissive: "#7a2408" }), glass = new THREE.MeshBasicMaterial({ color: "#1a2630" }), blade = new THREE.MeshBasicMaterial({ color: "#fff6e4" })
      const box = (x: number, y: number, z: number, mat: THREE.Material, px: number, py: number, pz: number) => { const q = new THREE.Mesh(new THREE.BoxGeometry(x, y, z), mat); q.position.set(px, py, pz); return q }
      const cabin = new THREE.Mesh(new THREE.SphereGeometry(30, 18, 14), skin); cabin.scale.set(1.75, 0.85, 0.95)
      const nose = new THREE.Mesh(new THREE.SphereGeometry(24, 16, 12), glass); nose.scale.set(1.2, 0.88, 0.85); nose.position.set(28, 0, 5)
      const boom = new THREE.Mesh(new THREE.CylinderGeometry(9, 4, 104, 10), skin); boom.rotation.z = Math.PI / 2; boom.position.set(-92, 0, 9)
      const rot = new THREE.Group(); rot.name = "rot"; rot.position.z = 48; rot.add(box(210, 9, 2.5, blade, 0, 0, 0), box(9, 210, 2.5, blade, 0, 0, 0))
      const disc = new THREE.Mesh(new THREE.CircleGeometry(105, 40), new THREE.MeshBasicMaterial({ color: "#fff6e4", transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false })); disc.position.z = 47
      h.add(cabin, nose, boom, rot, disc, box(44, 53, 9, trim, -8, 0, -3), box(20, 4, 42, trim, -142, 0, 24), box(26, 34, 4, trim, -122, 0, 10), box(9, 9, 22, trim, 0, 0, 36), box(88, 5, 5, blade, 4, 20, -40), box(88, 5, 5, blade, 4, -20, -40), box(5, 5, 20, blade, 18, 18, -30), box(5, 5, 20, blade, 18, -18, -30), box(5, 5, 20, blade, -18, 18, -30), box(5, 5, 20, blade, -18, -18, -30))
      h.traverse((o) => { o.frustumCulled = false }); this.scene.add(h); this.helis.set(id, h)
    }
    h.visible = true; h.scale.setScalar(scale)
    const [ax, ay] = toXY(this.f, a), [bx, by] = toXY(this.f, b)
    h.position.set(...this.flight(a, b, u))
    h.rotation.z = Math.atan2(by - ay, bx - ax); h.getObjectByName("rot")!.rotation.z = spin
  }
  hideHelis() { for (const h of this.helis.values()) h.visible = false }
  private lanes: THREE.Line[] = []
  private flight(a: LngLat, b: LngLat, u: number): [number, number, number] {
    const [ax, ay] = toXY(this.f, a), [bx, by] = toXY(this.f, b), za = this.height(a), zb = this.height(b)
    return [ax + (bx - ax) * u, ay + (by - ay) * u, za + (zb - za) * u + 60 + 420 * Math.min(1, 5 * u * (1 - u))]
  }
  /** the flight paths of the plan on show */
  setLanes(pairs: [LngLat, LngLat][]) {
    for (const l of this.lanes) { this.scene.remove(l); l.geometry.dispose(); (l.material as THREE.Material).dispose() }
    this.lanes = pairs.map(([a, b]) => {
      const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(Array.from({ length: 61 }, (_, i) => new THREE.Vector3(...this.flight(a, b, i / 60)))), new THREE.LineDashedMaterial({ color: "#fff3d6", dashSize: 70, gapSize: 50, transparent: true, opacity: 0.9 }))
      l.computeLineDistances(); l.frustumCulled = false; this.scene.add(l); return l
    })
  }
  showLanes(on: boolean) { for (const l of this.lanes) l.visible = on }

  /** forget all particles (after a jump in time) */
  calm() { for (const p of [this.smoke, this.flame, this.spark]) { const l = p.geometry.attributes.life as THREE.BufferAttribute, q = p.geometry.attributes.position as THREE.BufferAttribute; for (let i = 0; i < l.count; i++) { l.setX(i, 0); q.setXYZ(i, 0, 0, -1e6) } l.needsUpdate = q.needsUpdate = true } }
  /** advance smoke and sparks; `front` null hides them */
  blow(dt: number, fire: FirePainter | null) {
    const step = (pts: THREE.Points, st: Float32Array, n: number, rise: number, drift: number, ttl: number) => {
      const pos = pts.geometry.attributes.position as THREE.BufferAttribute, life = pts.geometry.attributes.life as THREE.BufferAttribute
      for (let i = 0; i < n; i++) {
        let l = life.getX(i)
        if (!fire) { pos.setXYZ(i, 0, 0, -1e6); life.setX(i, 0); continue }
        if (l <= 0 || l >= 1) {
          const k = fire.front()
          if (k < 0) { pos.setXYZ(i, 0, 0, -1e6); life.setX(i, 0); continue }
          if (l <= 0 && Math.random() > 0.06) continue
          const u = ((k % N) + Math.random()) / N, v = (Math.floor(k / N) + Math.random()) / N
          const at: LngLat = [this.f.w + u * (this.f.e - this.f.w), this.f.n - v * (this.f.n - this.f.s)]
          pos.setXYZ(i, (u * 2 - 1) * this.f.half, (1 - v * 2) * this.f.half, this.height([+at[0].toFixed(3), +at[1].toFixed(3)]) + 12)
          st[i * 5] = 0.7 + Math.random() * 0.7; life.setX(i, 0.01); continue
        }
        l += (dt / ttl) * st[i * 5]; life.setX(i, l)
        pos.setXYZ(i, pos.getX(i) + this.wind[0] * drift * dt * (0.3 + l), pos.getY(i) + this.wind[1] * drift * dt * (0.3 + l), pos.getZ(i) + rise * dt * st[i * 5])
      }
      pos.needsUpdate = life.needsUpdate = true
    }
    step(this.flame, this.fv, FLAME, 150, 60, 0.85)
    step(this.smoke, this.sv, SMOKE, 165, 210, 5.2)
    step(this.spark, this.kv, SPARK, 260, 330, 1.7)
  }

  render(_gl: WebGLRenderingContext | WebGL2RenderingContext, args: any) {
    const m = args?.defaultProjectionData?.mainMatrix ?? args?.modelViewProjectionMatrix ?? args
    this.cam.projectionMatrix.fromArray(m).multiply(this.local)
    this.cam.projectionMatrixInverse.copy(this.cam.projectionMatrix).invert()
    for (const b of this.beams) (b.mesh.material as THREE.ShaderMaterial).uniforms.k.value = 0.5 * Math.min(1, Math.max(0.2, 15.4 - this.map.getZoom()))
    this.calmCols = Math.min(1, Math.max(0.12, 15 - this.map.getZoom())) // columns fade when you come close, so people are visible
    const px = devicePixelRatio * Math.pow(2, this.map.getZoom() - 13)
    const size = (p: THREE.Points, v: number) => { (p.material as THREE.ShaderMaterial).uniforms.px.value = v }
    size(this.smoke, Math.min(2.4, px)); size(this.flame, Math.min(1.7, Math.max(0.6, px))); (this.flame.material as THREE.ShaderMaterial).uniforms.g.value = Math.min(1, Math.max(0.34, 1 - (this.map.getZoom() - 13.8) * 0.45)) // no white-out up close
    ; size(this.spark, Math.min(1.8, Math.max(0.7, px)))
    this.renderer.resetState()
    this.renderer.render(this.scene, this.cam)
  }
  onRemove() { this.clearArcs(); this.scene.traverse((o) => { const m = o as THREE.Mesh; m.geometry?.dispose?.(); const mt = m.material as THREE.Material | undefined; mt?.dispose?.() }) }
}
