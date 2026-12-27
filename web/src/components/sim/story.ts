import type { Cohort, Sim, World } from "@/lib/api"

/* Plain-English reading of a simulation: what happens, when, and how many people are where.
   Everything is derived from the simulator's fire arrival times and the plan's evacuation schedule. */

export type StoryEvent = {
  t: number
  kind: "order" | "arrive" | "fire-ok" | "fire-bad" | "fire-start"
  title: string
  detail: string
  zone: string
}

export type People = { total: number; safe: number; road: number; danger: number; home: number }

const fmt = (n: number) => Math.round(n).toLocaleString()
const end = (c: Cohort) => c.legs[c.legs.length - 1].t1

export function buildStory(world: World, sim: Sim): StoryEvent[] {
  const name = (id: string) => world.zones.find((z) => z.id === id)?.name ?? id
  const shelterZone = (sid: string) => world.shelters.find((s) => s.id === sid)?.zone
  const ev: StoryEvent[] = []
  for (const c of sim.cohorts) {
    if (!c.legs.length) continue
    const where = shelterZone(c.shelter)
    ev.push({ t: c.start, kind: "order", zone: c.zone, title: `${name(c.zone)} is told to leave`, detail: `${fmt(c.people)} people set out for shelter ${c.shelter}${where ? ` in ${name(where)}` : ""}` })
    ev.push({ t: end(c), kind: "arrive", zone: c.zone, title: `${fmt(c.people)} people from ${name(c.zone)} are safe`, detail: `They have reached shelter ${c.shelter}` })
  }
  for (const z of world.zones) {
    const e = sim.fire_eta_min[z.id]
    if (e == null || !Number.isFinite(e) || e > sim.horizon_min) continue
    const c = sim.cohorts.find((q) => q.zone === z.id && q.legs.length)
    if (e <= 1) ev.push({ t: 0, kind: "fire-start", zone: z.id, title: `Fire is already burning in ${z.name}`, detail: `${fmt(z.pop)} people live there` })
    else if (c && c.start < e) ev.push({ t: e, kind: "fire-ok", zone: z.id, title: `Fire reaches ${z.name}`, detail: `Evacuation was already under way (it began at minute ${Math.round(c.start)})` })
    else ev.push({ t: e, kind: "fire-bad", zone: z.id, title: `Fire reaches ${z.name}`, detail: `${fmt(z.pop)} people live here` })
  }
  return ev.sort((a, b) => a.t - b.t)
}

/* where everyone is at time t, estimated from the plan's schedule */
export function peopleAt(world: World, sim: Sim | null, t: number): People {
  const total = world.zones.reduce((a, z) => a + z.pop, 0)
  if (!sim) return { total, safe: 0, road: 0, danger: 0, home: total }
  let safe = 0, road = 0, danger = 0
  for (const c of sim.cohorts) {
    if (!c.legs.length) continue
    if (t >= end(c)) safe += c.people
    else if (t >= c.start) road += c.people
  }
  for (const z of world.zones) {
    const e = sim.fire_eta_min[z.id]
    if (e == null || !Number.isFinite(e) || t < e) continue
    const c = sim.cohorts.find((q) => q.zone === z.id && q.legs.length)
    const gone = c && t >= c.start ? c.people : 0
    danger += Math.max(0, z.pop - gone)
  }
  const home = Math.max(0, total - safe - road - danger)
  return { total, safe, road, danger, home }
}
