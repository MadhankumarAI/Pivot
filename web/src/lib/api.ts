export type Zone = { id: string; name: string; x: number; y: number; pop: number; vulnerable: number; hazard: number; eta: number | null }
export type Road = { id: string; name: string | null; from: string | null; to: string | null; length_m: number; capacity_vph: number; status: string }
export type Shelter = { id: string; zone: string; capacity: number; occupancy: number; status: string }
export type World = {
  zones: Zone[]; roads: Road[]; shelters: Shelter[]; hospitals: { id: string; zone: string; beds: number; status: string }[]
  resources: { id: string; type: string; qty: number; zone: string }[]
  weather: { wind_speed_ms?: number; wind_dir_deg?: number; temp_c?: number; rel_humidity_pct?: number; fuel_moisture_pct?: number }
  params: { horizon_min: number; alert_delay_min: number; free_speed_kmh: number }
}
export type Plan = { rationale: string; strategy_name: string; assumptions: unknown[]; actions: Record<string, any>[] }
export type Issue = { code: string; severity: string; path: string; message: string; entity: string | null }
export type Validation = { ok: boolean; stage: string; issues: Issue[]; n_actions?: number }
export type Leg = { road: string | null; from: string; to: string; t0: number; t1: number }
export type Cohort = { zone: string; shelter: string; start: number; legs: Leg[]; people: number }
export type Sim = {
  scores: Record<string, { robust: number; mean: number; worst: number; casualties: number; protected: number }>
  single_run: { score: number; flags: string[]; metrics: Record<string, number>; outcome: Record<string, number> }
  fire_eta_min: Record<string, number | null>; cohorts: Cohort[]; horizon_min: number; note: string
}
export type ModelStatus = { configured: boolean; ok: boolean; model?: string; dtype?: string; error?: string }
export type GenAttempt = { kind: string; ok: boolean; parsed: boolean; codes: string[]; tokens: number; seconds: number | null; note?: string }
export type GenResult = { valid: boolean; source: string; fallback: boolean; plan: Plan | null; attempts: GenAttempt[]; model: string | null; seconds: number; cached?: boolean; saved_at?: string }
export type Run = { id: string; family: string; seed: number; tier: string | null; real: boolean }
export type Episode = { id: string; family: string; seed: number; steps: number }
export type Claim = { claim: Record<string, any>; gate: { status: string; reasons: string[]; confidence: any; impact_share: number; question: string | null } }
export type Report = { claims: Claim[]; hypotheses: { id: string; label: string; p: number }[]; entropy: number }
export type EpisodeData = {
  id: string; family: string; seed: number; initial_plan: Plan; world0: World
  steps: { t: number; changes_text: string; payloads: Record<string, any>[]; world: World; outcome?: string; parsed?: boolean; decision?: string | null; reason?: string | null; stale_issues?: Issue[]; plan_issues?: Issue[]; plan?: Plan }[]
}

async function req<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined)
  if (!r.ok) throw new Error(`${r.status}: ${(await r.text()).slice(0, 300)}`)
  return r.json()
}

export const api = {
  catalog: () => req<{ runs: Run[]; episodes: Episode[] }>("/api/catalog"),
  world: (family: string, seed: number) => req<World>(`/api/world?family=${encodeURIComponent(family)}&seed=${seed}`),
  plans: (family: string, seed: number, runId?: string, label = false) => req<Record<string, Plan | null | string>>(`/api/plans?family=${encodeURIComponent(family)}&seed=${seed}${runId ? `&run_id=${runId}` : ""}${label ? "&label=true" : ""}`),
  validate: (family: string, seed: number, plan: Plan) => req<Validation>("/api/validate", { family, seed, plan }),
  simulate: (family: string, seed: number, plan: Plan) => req<Sim>("/api/simulate", { family, seed, plan }),
  report: (family: string, seed: number, text: string) => req<Report>("/api/report", { family, seed, text }),
  episode: (id: string) => req<EpisodeData>(`/api/episode/${id}`),
  scorecards: () => req<Record<string, any>>("/api/scorecards"),
  modelStatus: () => req<ModelStatus>("/api/model/status"),
  generate: (family: string, seed: number, attempts = 4) => req<GenResult>("/api/generate", { family, seed, attempts }),
}
