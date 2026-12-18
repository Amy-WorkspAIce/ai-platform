import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { followSuiteTheme } from "./suite/theme";
import { takeKeyFromUrl } from "./api";
import "./brand/fonts/fonts.css";
import "./brand/tokens.css";
import "./styles.css";

takeKeyFromUrl();

followSuiteTheme("ai-platform");

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
