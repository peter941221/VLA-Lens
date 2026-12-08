import { defineConfig } from "vite";
import { resolve } from "node:path";
import { createDiagnosticsMiddleware } from "./scripts/diagnostics_middleware.mjs";

export default defineConfig({
  plugins: [{
    name: "vla-local-diagnostics",
    configureServer(server) {
      server.middlewares.use("/__vla_diagnostics", createDiagnosticsMiddleware(resolve("gitignore/004_browser_diagnostics.jsonl")));
    },
  }],
});
