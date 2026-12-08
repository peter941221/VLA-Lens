type Detail = string | number | boolean;
type Event = { event: string; fields: Record<string, Detail> };

/** Buffer small structured diagnostics locally; never serialize observations or images. */
export function createDiagnostics(send: (events: Event[]) => Promise<void>, delayMs = 500) {
  const queue: Event[] = [];
  let timer: ReturnType<typeof setTimeout> | undefined;
  let sending = false;
  let disabled = false;
  async function flush(): Promise<void> {
    if (timer !== undefined) clearTimeout(timer);
    timer = undefined;
    if (sending || disabled || queue.length === 0) return;
    sending = true;
    const batch = queue.splice(0, 50);
    try { await send(batch); }
    catch { disabled = true; queue.length = 0; }
    finally {
      sending = false;
      if (!disabled && queue.length > 0 && timer === undefined) timer = setTimeout(() => void flush(), delayMs);
    }
  }
  return {
    log(event: string, fields: Record<string, Detail> = {}) {
      if (disabled) return;
      if (queue.length >= 200) queue.shift();
      queue.push({ event, fields });
      if (timer === undefined && !sending) timer = setTimeout(() => void flush(), delayMs);
    },
    flush,
  };
}
