import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  build: {
    target: "es2022",
    chunkSizeWarningLimit: 650,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules/three")) return "three";
          if (id.includes("/src/data/") || id.includes("/src/scenes/routing.ts")) return "model-data";
          return undefined;
        },
      },
    },
  },
});
