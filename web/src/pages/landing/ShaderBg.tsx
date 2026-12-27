import { useMemo, useRef, type MutableRefObject } from "react"
import { Canvas, useFrame } from "@react-three/fiber"
import * as THREE from "three"
import type { MotionValue } from "motion/react"

/* The page background is the simulation: a topographic map, a fire front that advances as you scroll
   (uphill burns faster, noise bends the edge), and a lamp that follows the cursor. */

const VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}`

const FRAG = /* glsl */ `
varying vec2 vUv;
uniform float uTime;
uniform float uProg;
uniform vec2 uRes;
uniform vec2 uMouse;

float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}
float fbm(vec2 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 5; i++) { v += a * noise(p); p = p * 2.03 + vec2(17.1, 9.7); a *= 0.5; }
  return v;
}

void main() {
  float aspect = uRes.x / uRes.y;
  vec2 uv = (vUv - 0.5) * vec2(aspect, 1.0);
  float ter = fbm(uv * 2.2 + vec2(3.0, 1.0));

  float lv = ter * 16.0;
  float minor = 1.0 - smoothstep(0.0, 1.5 * fwidth(lv), abs(fract(lv - 0.5) - 0.5));
  float lv2 = lv / 5.0;
  float major = 1.0 - smoothstep(0.0, 2.2 * fwidth(lv2), abs(fract(lv2 - 0.5) - 0.5));

  vec2 ig = vec2(-0.42 * aspect, -0.18);
  vec2 d2 = uv - ig;
  d2.x *= 0.78;
  float warp = (fbm(uv * 3.5 + uTime * 0.04) - 0.5) * 0.42;
  float dist = length(d2) + warp - (ter - 0.5) * 0.35;
  float reach = 0.17 + uProg * 1.85 + 0.015 * sin(uTime * 0.7);
  float front = reach - dist;
  float burned = smoothstep(-0.005, 0.012, front);
  float behind = smoothstep(0.0, 0.5, front);
  float rim = exp(-pow(front * 11.0, 2.0));
  float flick = 0.65 + 0.35 * noise(uv * 14.0 + uTime * 1.6);

  vec3 ink = vec3(0.039, 0.031, 0.024);
  vec3 bone = vec3(0.937, 0.902, 0.827);
  vec3 ember = vec3(1.0, 0.353, 0.122);
  vec3 amber = vec3(1.0, 0.71, 0.24);
  vec3 route = vec3(0.263, 1.0, 0.659);

  vec3 col = ink + vec3(0.012, 0.010, 0.008) * ter * 2.0;
  col += bone * (minor * 0.10 + major * 0.22) * (1.0 - burned) * 0.9;
  vec3 ash = mix(ember, vec3(0.25, 0.18, 0.14), behind);
  col += ash * (minor * 0.20 + major * 0.40) * burned * (1.0 - 0.40 * behind);
  col += mix(ember, vec3(0.1, 0.04, 0.02), behind) * 0.10 * burned * (1.0 - behind);
  col += (ember * 0.9 + amber * 0.5 * flick) * rim * 0.55 * flick;
  col += amber * exp(-pow(front * 40.0, 2.0)) * 0.5 * flick;
  col += amber * (minor + major) * rim * 0.6;

  float ml = smoothstep(0.38, 0.0, length(uv - uMouse));
  col += bone * (minor * 0.18 + major * 0.3) * ml;
  col += route * major * ml * 0.10;

  float vg = smoothstep(1.25, 0.35, length(uv * vec2(0.8, 1.0)));
  col *= mix(0.45, 1.0, vg);
  gl_FragColor = vec4(col, 1.0);
}`

function Plane({ progress, mouse, still }: { progress: MotionValue<number>; mouse: MutableRefObject<[number, number]>; still: boolean }) {
  const uniforms = useMemo(() => ({ uTime: { value: 0 }, uProg: { value: 0 }, uRes: { value: new THREE.Vector2(1, 1) }, uMouse: { value: new THREE.Vector2(0, 0) } }), [])
  const cur = useRef(0)
  const mat = useRef<THREE.ShaderMaterial>(null)
  useFrame((state, dt) => {
    // write to the material's own uniforms: R3F gives the material a copy of the object passed in props
    const u = mat.current?.uniforms
    if (!u) return
    const k = Math.min(1, dt * 3.5)
    cur.current += (Math.min(1, Math.max(0, progress.get())) - cur.current) * (still ? 1 : k)
    u.uProg.value = cur.current
    if (!still) u.uTime.value = state.clock.elapsedTime
    const aspect = state.size.width / state.size.height
    u.uRes.value.set(state.size.width, state.size.height)
    const [mx, my] = mouse.current
    u.uMouse.value.x += ((mx - 0.5) * aspect - u.uMouse.value.x) * Math.min(1, dt * 6)
    u.uMouse.value.y += (0.5 - my - u.uMouse.value.y) * Math.min(1, dt * 6)
  })
  return (
    <mesh frustumCulled={false}>
      <planeGeometry args={[2, 2]} />
      <shaderMaterial ref={mat} uniforms={uniforms} vertexShader={VERT} fragmentShader={FRAG} depthTest={false} depthWrite={false} />
    </mesh>
  )
}

export default function ShaderBg({ progress, mouse, still }: { progress: MotionValue<number>; mouse: MutableRefObject<[number, number]>; still: boolean }) {
  return (
    <Canvas dpr={[1, 1.5]} gl={{ antialias: false, alpha: false, powerPreference: "high-performance" }} camera={{ position: [0, 0, 1] }}>
      <Plane progress={progress} mouse={mouse} still={still} />
    </Canvas>
  )
}
