import type { FeatureCollection, LineString, Polygon } from "geojson"
import type { Plan, Sim } from "@/lib/api"

export type LngLat = [number, number]
export type Geo = {
  site: string; name: string; center: LngLat; bbox: [number, number, number, number]
  zones: { id: string; lon: number; lat: number }[]
  streets: FeatureCollection<LineString, { cls: "major" | "mid" | "minor"; name?: string }>
  buildings: FeatureCollection<Polygon, { zone: string; h: number }>
  links: Record<string, { coords: LngLat[]; snapped: boolean }>
  shelters: { id: string; zone: string; lon: number; lat: number; name: string | null; assumed: boolean }[]
  hospitals: { id: string; zone: string; lon: number; lat: number; name: string | null }[]
  imagery: { attribution: string; maxzoom: number }
  assumptions: string[]
}
export type Tick = { t: number; casualties: number; safe: number; moving: number; stranded: number; home: number }
export type Airlift = { zone: string; shelter: string; resource: string; start: number; sorties: { t0: number; t1: number; people: number }[] }
/** people entering one road: steps = [minute, let in, still waiting, limit], one row per time step in use */
export type Traffic = { steps: [number, number, number, number][]; by: Record<string, number> }
export type Physics = { step_min: number; persons_per_vehicle: number; background_traffic: number; speed_kmh: number }
export type LiveSim = Sim & { trace: Tick[]; airlifts?: Airlift[]; traffic?: Record<string, Traffic>; departures?: Record<string, [number, number][]>; physics?: Physics }
export type Candidate = {
  id: string; label: string; author: "model" | "rules" | "optimiser" | "search"; plan: Plan
  status: "winner" | "beaten" | "rejected"; issues: { code: string; message: string }[] | string[]
  casualties: { A: number; B: number; C: number } | null; evacuated_zones: string[] | number; airlifts: number; why: string
}
export type Explored = { routes: { zone: string; shelter: string; roads: string[] }[]; airlifts?: { zone: string; shelter: string }[]; casualties: number; accepted: boolean }
export type Council = {
  seconds: number; sims_run: number; plans_tested: number; blocked: string[]
  model_id: string; winner_id: string; model_source: string
  candidates: Candidate[]; explored: Explored[]; reasons: string[]
  sims: { model: LiveSim; winner: LiveSim }; cut_off_zones: string[]
}
