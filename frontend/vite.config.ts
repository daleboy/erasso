import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 48292,
    strictPort: true,
    proxy: {
      "/api": "http://localhost:48291",
    },
  },
  preview: {
    port: 48292,
    strictPort: true,
  },
});
