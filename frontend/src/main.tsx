import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { followSuiteTheme } from "@amy-workspaice/suite/theme";
import { takeKeyFromUrl } from "./api";
import "./brand/fonts/fonts.css";
import "./brand/tokens.css";
import "./styles.css";

followSuiteTheme("ai-platform");

void takeKeyFromUrl().then((signInError) =>
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <App signInError={signInError} />
    </StrictMode>,
  ),
);
