import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Node global available when Vite loads this config (no @types/node dependency needed).
declare const process: { env: Record<string, string | undefined> };

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": process.env.COGNITIX_API ?? "http://127.0.0.1:8000" },
  },
});
