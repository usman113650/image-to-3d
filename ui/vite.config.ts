import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development `npm run dev` serves the UI and passes /api to the engine (`i23d app --no-browser`).
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8723" } },
  build: { chunkSizeWarningLimit: 1200 },
});
