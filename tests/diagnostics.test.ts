import assert from "node:assert/strict";
import test from "node:test";
import { createServer } from "node:http";
import { mkdtemp, readFile, rmdir, unlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createDiagnostics } from "../src/diagnostics.ts";
import { createDiagnosticsMiddleware } from "../scripts/diagnostics_middleware.mjs";

test("batches local diagnostic events and stops if the sink is unavailable", async () => {
  const batches: unknown[][] = [];
  const log = createDiagnostics(async (events) => { batches.push(events); }, 60_000);
  log.log("replay.load_started", { size: 12 });
  log.log("replay.load_failed", { message: "invalid" });
  await log.flush();
  assert.equal(batches.length, 1);
  assert.equal(batches[0].length, 2);
  const failed = createDiagnostics(async () => { throw new Error("offline"); }, 60_000);
  failed.log("camera.error");
  await failed.flush();
  failed.log("camera.error");
  await failed.flush();
});

test("local diagnostic endpoint restricts origins and redacts non-diagnostic data", async () => {
  const dir = await mkdtemp(join(tmpdir(), "vla-diagnostics-"));
  const file = join(dir, "events.jsonl");
  const server = createServer(createDiagnosticsMiddleware(file));
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("Expected TCP listener");
  const url = `http://127.0.0.1:${address.port}/`;
  try {
    const response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json", Origin: url.slice(0, -1) }, body: JSON.stringify({ events: [{ event: "replay.load_failed", fields: { message: "bad data:image/jpeg;base64,secret C:\\private\\file", size: 123, image: "secret-image", state: [1, 2] } }] }) });
    assert.equal(response.status, 204);
    const entry = JSON.parse((await readFile(file, "utf8")).trim());
    assert.equal(entry.event, "replay.load_failed");
    assert.equal(entry.fields.size, 123);
    assert.doesNotMatch(JSON.stringify(entry), /secret|private/);
    assert.equal(entry.fields.image, undefined);
    const rejected = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json", Origin: "https://example.org" }, body: "{}" });
    assert.equal(rejected.status, 403);
    const oversized = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: " ".repeat(33_000) });
    assert.equal(oversized.status, 413);
  } finally {
    await new Promise<void>((resolve, reject) => server.close((error) => error ? reject(error) : resolve()));
    await unlink(file);
    await rmdir(dir);
  }
});
