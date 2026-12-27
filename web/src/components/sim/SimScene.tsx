import { useMemo, useRef, useState } from "react"
import { Canvas, useFrame } from "@react-three/fiber"
import { Html, Line, OrbitControls } from "@react-three/drei"
import * as THREE from "three"
import type { Sim, World } from "@/lib/api"

type Props = {
  world: World
  sim: Sim | null
  t: number // minutes since plan start
  selected: string | null
  onSelect: (id: string | null) => void
  blockedRoads?: string[]
}

const FIRE = new THREE.Color("#ff5a1f")
const SAFE = new THREE.Color("#cfc3ab")
const WARN = new THREE.Color("#ffb020")

function useLayout(world: World) {
  return useMemo(() => {
    const xs = world.zones.map((z) => z.x)
    const ys = world.zones.map((z) => z.y)
    const cx = (Math.min(...xs) + Math.max(...xs)) / 2
    const cy = (Math.min(...ys) + Math.max(...ys)) / 2
    const ext = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 1)
    const s = 15 / ext
    const pos: Record<string, [number, number]> = {}
    for (const z of world.zones) pos[z.id] = [(z.x - cx) * s, -(z.y - cy) * s]
    const maxPop = Math.max(...world.zones.map((z) => z.pop), 1)
    return { pos, maxPop, size: Math.max(18, ext * s * 1.35) }
  }, [world])
}

function Flames({ x, z, h, on }: { x: number; z: number; h: number; on: boolean }) {
  const group = useRef<THREE.Group>(null)
  const seeds = useMemo(() => Array.from({ length: 7 }, (_, i) => ({ a: (i / 7) * Math.PI * 2, r: 0.12 + (i % 3) * 0.08, ph: i * 0.9 })), [])
  useFrame((st) => {
    if (!group.current) return
    group.current.children.forEach((c, i) => {
      const s = seeds[i]
      const k = (Math.sin(st.clock.elapsedTime * 3 + s.ph) + 1) / 2
      c.scale.set(0.6 + k * 0.5, 0.7 + k * 1.3, 0.6 + k * 0.5)
      c.position.y = h + 0.25 * (0.6 + k)
    })
  })
  if (!on) return null
  return (
    <group ref={group} position={[x, 0, z]}>
      {seeds.map((s, i) => (
        <mesh key={i} position={[Math.cos(s.a) * s.r, h, Math.sin(s.a) * s.r]}>
          <coneGeometry args={[0.13, 0.55, 6]} />
          <meshStandardMaterial color={i % 2 ? "#ffb020" : "#ff4d1a"} emissive={i % 2 ? "#ff9a00" : "#ff3b00"} emissiveIntensity={2.2} transparent opacity={0.92} />
        </mesh>
      ))}
      <pointLight position={[0, h + 0.8, 0]} color="#ff6a2a" intensity={6} distance={4} />
    </group>
  )
}

function ZoneBar({ id, name, pop, x, z, maxPop, eta, t, selected, onSelect, hasEvac }: { id: string; name: string; pop: number; x: number; z: number; maxPop: number; eta: number | null; t: number; selected: boolean; onSelect: () => void; hasEvac: boolean }) {
  const mesh = useRef<THREE.Mesh>(null)
  const [hover, setHover] = useState(false)
  const h = 0.25 + Math.sqrt(pop / maxPop) * 1.6
  const burned = eta != null && t >= eta
  const soon = eta != null && !burned && eta - t < 90
  const col = useMemo(() => (burned ? FIRE : soon ? WARN : SAFE), [burned, soon])
  useFrame((_, d) => {
    if (!mesh.current) return
    const m = mesh.current.material as THREE.MeshPhysicalMaterial
    m.color.lerp(burned ? new THREE.Color("#3a1f1a") : col, Math.min(1, d * 5))
    m.emissive.lerp(burned ? FIRE : soon ? WARN : new THREE.Color("#000000"), Math.min(1, d * 4))
    m.emissiveIntensity = burned ? 0.6 : soon ? 0.25 : 0
    const target = hover || selected ? 1.12 : 1
    mesh.current.scale.y += (target - mesh.current.scale.y) * Math.min(1, d * 8)
  })
  return (
    <group position={[x, 0, z]}>
      <mesh ref={mesh} position={[0, h / 2, 0]} onClick={(e) => (e.stopPropagation(), onSelect())} onPointerOver={(e) => (e.stopPropagation(), setHover(true))} onPointerOut={() => setHover(false)} castShadow>
        <cylinderGeometry args={[0.36, 0.42, h, 28]} />
        <meshPhysicalMaterial color={SAFE} roughness={0.25} metalness={0.1} transmission={0.15} clearcoat={1} />
      </mesh>
      {(selected || hover) && (
        <mesh position={[0, 0.03, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.55, 0.62, 40]} />
          <meshBasicMaterial color="#ff5a1f" />
        </mesh>
      )}
      {soon && !burned && (
        <mesh position={[0, 0.03, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.5, 0.56, 40]} />
          <meshBasicMaterial color="#ffb020" transparent opacity={0.8} />
        </mesh>
      )}
      <Flames x={0} z={0} h={h} on={burned} />
      {(hover || selected) && (
        <Html position={[0, h + 0.9, 0]} center distanceFactor={14} style={{ pointerEvents: "none" }}>
          <div className="glass-strong whitespace-nowrap rounded-lg px-2.5 py-1.5 text-[11px] text-foreground">
            <div className="font-semibold">{name} <span className="font-mono text-muted-foreground">{id}</span></div>
            <div className="text-muted-foreground">{pop.toLocaleString()} people · fire {eta == null ? "does not reach" : `reaches at ${Math.round(eta)} min`}{hasEvac ? " · evacuating" : ""}</div>
          </div>
        </Html>
      )}
    </group>
  )
}

function Evacuees({ sim, pos, t }: { sim: Sim; pos: Record<string, [number, number]>; t: number }) {
  const group = useRef<THREE.Group>(null)
  const dots = useMemo(() => sim.cohorts.flatMap((c, ci) => Array.from({ length: Math.min(14, Math.max(3, Math.round(c.people / 120))) }, (_, k) => ({ c, ci, off: k * 1.1 }))), [sim])
  useFrame(() => {
    if (!group.current) return
    group.current.children.forEach((m, i) => {
      const { c, off } = dots[i]
      const end = c.legs.length ? c.legs[c.legs.length - 1].t1 : c.start
      const tt = t - off
      if (tt < c.start || !c.legs.length) {
        m.visible = false
        return
      }
      const leg = c.legs.find((l) => tt <= l.t1) ?? c.legs[c.legs.length - 1]
      const f = tt >= end ? 1 : Math.min(1, Math.max(0, (tt - leg.t0) / Math.max(0.1, leg.t1 - leg.t0)))
      const a = pos[leg.from], b = pos[leg.to]
      if (!a || !b) return (m.visible = false)
      m.visible = true
      m.position.set(a[0] + (b[0] - a[0]) * f, 0.22 + Math.sin(tt * 0.9 + i) * 0.04, a[1] + (b[1] - a[1]) * f)
    })
  })
  return (
    <group ref={group}>
      {dots.map((_, i) => (
        <mesh key={i}>
          <sphereGeometry args={[0.07, 10, 10]} />
          <meshStandardMaterial color="#22d3a6" emissive="#22d3a6" emissiveIntensity={1.4} />
        </mesh>
      ))}
    </group>
  )
}

function Shelter({ x, z, name, occupancy, capacity, open }: { x: number; z: number; name: string; occupancy: number; capacity: number; open: boolean }) {
  const ref = useRef<THREE.Mesh>(null)
  useFrame((st) => {
    if (ref.current) {
      ref.current.rotation.y = st.clock.elapsedTime * 0.8
      ref.current.position.y = 2.1 + Math.sin(st.clock.elapsedTime * 1.6) * 0.1
    }
  })
  return (
    <group position={[x, 0, z]}>
      <mesh ref={ref} position={[0, 2.1, 0]}>
        <octahedronGeometry args={[0.28]} />
        <meshStandardMaterial color={open ? "#22d3a6" : "#94a3b8"} emissive={open ? "#22d3a6" : "#64748b"} emissiveIntensity={0.9} />
      </mesh>
      <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[0.5, 0.58, 48]} />
        <meshBasicMaterial color={open ? "#22d3a6" : "#94a3b8"} />
      </mesh>
      <Html position={[0, 2.65, 0]} center distanceFactor={22} style={{ pointerEvents: "none" }}>
        <div className="whitespace-nowrap rounded-md bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-600 backdrop-blur dark:text-emerald-300">{name} · {occupancy}/{capacity}</div>
      </Html>
    </group>
  )
}

function Scene({ world, sim, t, selected, onSelect }: Props) {
  const { pos, maxPop, size } = useLayout(world)
  const eta = (id: string) => (sim ? sim.fire_eta_min[id] ?? null : world.zones.find((z) => z.id === id)?.eta ?? null)
  const evacZones = useMemo(() => new Set(sim?.cohorts.map((c) => c.zone) ?? []), [sim])
  const zoneName = (id: string) => world.zones.find((z) => z.id === id)?.name ?? id
  return (
    <>
      <ambientLight intensity={0.9} />
      <directionalLight position={[8, 14, 6]} intensity={1.6} castShadow />
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.01, 0]} receiveShadow>
        <circleGeometry args={[size * 0.62, 72]} />
        <meshStandardMaterial color="#1d1510" transparent opacity={0.9} />
      </mesh>
      <gridHelper args={[size * 1.2, 36, "#5a4632", "#2a1f16"]} position={[0, 0, 0]} />
      {world.roads.map((r) => {
        const a = r.from ? pos[r.from] : null, b = r.to ? pos[r.to] : null
        if (!a || !b) return null
        const bad = r.status === "blocked" || r.status === "closed"
        return <Line key={r.id} points={[[a[0], 0.04, a[1]], [b[0], 0.04, b[1]]]} color={bad ? "#ef4444" : r.status === "congested" ? "#f59e0b" : "#7a6c5a"} lineWidth={bad ? 3 : 1.6} dashed={bad} dashSize={0.25} gapSize={0.18} />
      })}
      {sim?.cohorts.flatMap((c) => c.legs.map((l, i) => {
        const a = pos[l.from], b = pos[l.to]
        return a && b ? <Line key={c.zone + i} points={[[a[0], 0.07, a[1]], [b[0], 0.07, b[1]]]} color="#22d3a6" lineWidth={3} transparent opacity={0.55} /> : null
      }))}
      {world.zones.map((z) => (
        <ZoneBar key={z.id} id={z.id} name={z.name} pop={z.pop} x={pos[z.id][0]} z={pos[z.id][1]} maxPop={maxPop} eta={eta(z.id)} t={t} selected={selected === z.id} onSelect={() => onSelect(selected === z.id ? null : z.id)} hasEvac={evacZones.has(z.id)} />
      ))}
      {world.shelters.map((s) => {
        const p = pos[s.zone]
        return p ? <Shelter key={s.id} x={p[0]} z={p[1]} name={zoneName(s.zone)} occupancy={s.occupancy} capacity={s.capacity} open={s.status === "open"} /> : null
      })}
      {sim && <Evacuees sim={sim} pos={pos} t={t} />}
      <OrbitControls makeDefault enablePan={false} minDistance={8} maxDistance={45} maxPolarAngle={Math.PI / 2.15} autoRotate={!selected} autoRotateSpeed={0.35} />
    </>
  )
}

export default function SimScene(props: Props) {
  return (
    <Canvas shadows camera={{ position: [13, 15, 19], fov: 46 }} dpr={[1, 1.8]} onPointerMissed={() => props.onSelect(null)}>
      <Scene {...props} />
    </Canvas>
  )
}
