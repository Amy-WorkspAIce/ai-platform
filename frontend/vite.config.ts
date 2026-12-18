import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backend = process.env.AMY_BACKEND_URL ?? "http://localhost:8484";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/v1": backend,
      "/api": backend,
      "/health": backend,
    },
  },
});
