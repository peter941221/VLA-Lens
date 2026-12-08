import { appendFile, mkdir, stat } from "node:fs/promises";
import { dirname } from "node:path";

const MAX_BODY_BYTES = 32_768;
const MAX_LOG_BYTES = 5_000_000;
const ALLOWED_FIELDS = new Set(["stage", "outcome", "reason", "message", "size", "durationMs", "obsId", "physicsStep", "simTime", "fps", "maxFrameMs", "requestId", "camera", "model", "backend", "count", "width", "height", "mode", "sessionId", "userAgent", "imageCount", "hasInspection"]);

function sanitizedString(value) {
  return value.replace(/data:[^\s]*/gi, "[data removed]")
    .replace(/https?:\/\/[^\s]+/gi, "[url removed]")
    .replace(/[A-Za-z]:[\\/][^\s]+/g, "[path removed]")
    .replace(/\/(?:home|mnt|Users|tmp)\/[^\s]+/g, "[path removed]")
    .replace(/[\r\n\t]/g, " ").slice(0, 300);
}

export function createDiagnosticsMiddleware(logPath) {
  let pendingWrite = Promise.resolve();
  return function diagnosticsMiddleware(req, res) {
    const remote = req.socket.remoteAddress;
    if (!["127.0.0.1", "::1", "::ffff:127.0.0.1"].includes(remote)) { res.writeHead(403).end(); return; }
    const origin = req.headers.origin;
    if (origin && origin !== `http://${req.headers.host}` && origin !== `https://${req.headers.host}`) { res.writeHead(403).end(); return; }
    if (req.method !== "POST" || !String(req.headers["content-type"] ?? "").startsWith("application/json")) { res.writeHead(405).end(); return; }
    let size = 0;
    const chunks = [];
    req.on("data", (chunk) => {
      size += chunk.length;
      if (size <= MAX_BODY_BYTES) chunks.push(chunk);
    });
    req.on("end", () => {
      if (size > MAX_BODY_BYTES) { res.writeHead(413).end(); return; }
      let payload;
      try { payload = JSON.parse(Buffer.concat(chunks).toString("utf8")); }
      catch { res.writeHead(400).end(); return; }
      if (!payload || !Array.isArray(payload.events) || payload.events.length < 1 || payload.events.length > 50) { res.writeHead(400).end(); return; }
      const records = [];
      for (const event of payload.events) {
        if (!event || typeof event.event !== "string" || !/^[a-z0-9_.-]{1,80}$/.test(event.event)) { res.writeHead(400).end(); return; }
        const fields = {};
        if (event.fields && typeof event.fields === "object" && !Array.isArray(event.fields)) {
          for (const [key, value] of Object.entries(event.fields)) {
            if (!ALLOWED_FIELDS.has(key)) continue;
            if (typeof value === "string") fields[key] = sanitizedString(value);
            else if (typeof value === "boolean" || (typeof value === "number" && Number.isFinite(value))) fields[key] = value;
          }
        }
        records.push(JSON.stringify({ receivedAt: new Date().toISOString(), event: event.event, fields }));
      }
      const write = async () => {
        await mkdir(dirname(logPath), { recursive: true });
        const existingSize = await stat(logPath).then((info) => info.size, (error) => error.code === "ENOENT" ? 0 : Promise.reject(error));
        const content = `${records.join("\n")}\n`;
        if (existingSize + Buffer.byteLength(content) > MAX_LOG_BYTES) { res.writeHead(507).end(); return; }
        await appendFile(logPath, content, "utf8");
        res.writeHead(204).end();
      };
      pendingWrite = pendingWrite.then(write).catch(() => { if (!res.headersSent) res.writeHead(500).end(); });
    });
    req.on("error", () => { if (!res.headersSent) res.writeHead(400).end(); });
  };
}
