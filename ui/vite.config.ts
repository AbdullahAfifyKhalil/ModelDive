import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The build lands inside the Python package so `pip install modeldive` ships it.
// For UI development run `modeldive --no-browser` and `npm run dev` side by side,
// then open the printed ModelDive URL on the Vite port instead.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/modeldive/server/static", emptyOutDir: true },
  server: { proxy: { "/api": "http://127.0.0.1:8765" } },
});
