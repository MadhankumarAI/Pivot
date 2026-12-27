import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"
import path from "node:path"

export default defineConfig({
  plugins: [react()],
  resolve: { alias: { "@": path.resolve(__dirname, "src") }, dedupe: ["react", "react-dom"] },
  worker: { format: "es" },
  server: { port: 5173, proxy: { "/api": process.env.PIVOT_API ?? "http://127.0.0.1:8000" } },
})
