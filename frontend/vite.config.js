import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// /api calls are forwarded to the FastAPI backend, so the browser never talks to PostgreSQL.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://localhost:8000" } },
});
