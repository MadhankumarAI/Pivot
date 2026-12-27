import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export const pct = (x: number | null | undefined, d = 0) => (x == null || Number.isNaN(x) ? "–" : `${(x * 100).toFixed(d)}%`)
export const num = (x: number | null | undefined, d = 2) => (x == null || Number.isNaN(x) ? "–" : x.toFixed(d))
export const signed = (x: number | null | undefined, d = 3) => (x == null || Number.isNaN(x) ? "–" : `${x >= 0 ? "+" : ""}${x.toFixed(d)}`)
