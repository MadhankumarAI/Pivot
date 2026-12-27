import { lazy, Suspense } from "react"
import { Route, Routes, useLocation } from "react-router-dom"
import { AnimatePresence, motion } from "motion/react"
import { TooltipProvider } from "@/components/ui/primitives"
import Landing from "@/pages/Landing"

const Dashboard = lazy(() => import("@/pages/Dashboard"))

export default function App() {
  const loc = useLocation()
  return (
    <TooltipProvider>
      <AnimatePresence mode="wait">
        <motion.div key={loc.pathname.startsWith("/dashboard") ? "d" : "l"} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}>
          <Suspense fallback={<div className="grid h-screen place-items-center text-sm text-muted-foreground">Loading…</div>}>
            <Routes location={loc}>
              <Route path="/" element={<Landing />} />
              <Route path="/dashboard/*" element={<Dashboard />} />
            </Routes>
          </Suspense>
        </motion.div>
      </AnimatePresence>
    </TooltipProvider>
  )
}
