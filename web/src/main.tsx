import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import { BrowserRouter } from "react-router-dom"
import "@fontsource/big-shoulders-display/latin-500.css"
import "@fontsource/big-shoulders-display/latin-800.css"
import "@fontsource/big-shoulders-display/latin-900.css"
import "@fontsource/instrument-serif/latin-400.css"
import "@fontsource/instrument-serif/latin-400-italic.css"
import "@fontsource-variable/martian-mono/wdth.css"
import "@fontsource-variable/inter"
import "./index.css"
import App from "./App"

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </StrictMode>,
)
