import { useEffect, useRef } from "react"
import { useInView, useReducedMotion } from "motion/react"

/* Vanta effects need three r134, so they run on an aliased copy ("three-r134") passed in through the THREE option.
   Each effect is created only while its section is near the viewport and destroyed when it leaves, so the page
   never holds more WebGL contexts than it needs. Reduced motion or no WebGL: the section keeps its CSS fallback. */

type Kind = "halo" | "fog"
type Effect = { destroy: () => void }

function hasWebGL() {
  try {
    const c = document.createElement("canvas")
    return !!(c.getContext("webgl2") || c.getContext("webgl"))
  } catch {
    return false
  }
}

export default function VantaBg({ kind, options, className }: { kind: Kind; options: Record<string, unknown>; className?: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const near = useInView(ref, { margin: "200px" })
  const reduce = useReducedMotion()

  useEffect(() => {
    if (!near || reduce || !hasWebGL()) return
    let effect: Effect | null = null
    let dead = false
    ;(async () => {
      const THREE = await import("three-r134")
      if (kind === "halo") await import("vanta/dist/vanta.halo.min")
      else await import("vanta/dist/vanta.fog.min")
      // the Vanta builds register themselves on window.VANTA instead of exporting a function
      const reg = (window as unknown as { VANTA?: Record<string, (o: unknown) => Effect> }).VANTA
      const factory = reg?.[kind === "halo" ? "HALO" : "FOG"]
      if (!factory) throw new Error("Vanta did not register " + kind)
      if (dead || !ref.current) return
      effect = factory({ el: ref.current, THREE, mouseControls: true, touchControls: true, gyroControls: false, minHeight: 200, minWidth: 200, ...options })
    })().catch((err) => { console.warn("[vanta] effect not started, keeping the CSS fallback:", err) })
    return () => { dead = true; effect?.destroy() }
  }, [near, reduce, kind, options])

  return <div ref={ref} className={className} aria-hidden="true" />
}
