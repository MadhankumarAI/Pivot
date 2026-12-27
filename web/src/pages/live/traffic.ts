import type { World } from "@/lib/api"
import type { LiveSim } from "./types"

export type RoadNow = {
  km: number; vph: number; status: string; share: number; vph_free: number; people_h: number; ppv: number; minutes: number; kmh: number
  on: number; perKm: number; gap: number | null; load: number; waiting: number; done: number; total: number; peak: number; peakAt: number; peakWait: number; clear: number | null; from: [string, number][]
}
/** one road at minute t, in vehicles; everything is read off the simulated run, nothing is smoothed or guessed */
export function roadNow(world: World, sim: LiveSim, id: string, t: number): RoadNow | null {
  const r = world.roads.find((x) => x.id === id), ph = sim.physics; if (!r || !ph) return null
  const tr = sim.traffic?.[id], steps = tr?.steps ?? [], ppv = ph.persons_per_vehicle, dt = ph.step_min
  const factor = ({ open: 1, restricted: 0.6, congested: 0.5 } as Record<string, number>)[r.status] ?? 0
  const limit = steps[0]?.[3] ?? (r.capacity_vph * factor * (1 - ph.background_traffic) * ppv * dt) / 60
  const minutes = (r.length_m / 1000 / ph.speed_kmh) * 60, stay = Math.max(1, Math.ceil(minutes / dt)) * dt
  const now = steps.find((s) => t > s[0] - dt && t <= s[0])
  // people let in during a step are spread over it; each stays for the drive time
  const on = steps.reduce((a, s) => a + s[1] * Math.max(0, Math.min(t, s[0]) - Math.max(t - minutes, s[0] - dt)) / dt, 0) / ppv
  const top = steps.reduce((a, s) => (s[1] > a[1] ? s : a), [0, 0, 0, 0] as number[]), last = steps.filter((s) => s[1] > 0.05).pop()
  const km = r.length_m / 1000, vph_free = ((limit / ppv) * 60) / dt
  return {
    km, vph: r.capacity_vph, status: r.status, share: ph.background_traffic, vph_free, people_h: (limit * 60) / dt, ppv, minutes, kmh: ph.speed_kmh,
    on, perKm: on / km, gap: on >= 1.5 ? (km * 1000) / on : null, load: now && now[3] ? now[1] / now[3] : 0, waiting: (now?.[2] ?? 0) / ppv,
    done: steps.reduce((a, s) => a + s[1] * Math.min(1, Math.max(0, (t - s[0] + dt) / dt)), 0), total: steps.reduce((a, s) => a + s[1], 0),
    peak: limit ? top[1] / limit : 0, peakAt: top[0], peakWait: Math.max(0, ...steps.map((s) => s[2])) / ppv, clear: last ? last[0] + stay : null,
    from: Object.entries(tr?.by ?? {}).sort((a, b) => b[1] - a[1]),
  }
}
