// Drives the extension in the headless browser from browser.sh: waits for the page, presses Listen,
// samples the tracker readout every second, takes screenshots (SHOTS=5,10), runs EVAL=<js> in the
// page at second EVAL_AT, and lists every console error or uncaught exception at the end.
// Usage: TITLE=Baqarah bun check.ts <seconds>
import { appendFileSync, mkdirSync } from "node:fs";
const dir = process.env.E2E_DIR ?? `${process.env.TMPDIR ?? "/tmp"}/qv-e2e`;
mkdirSync(dir, { recursive: true });
const say = (...a: unknown[]) => { const l = a.join(" "); console.log(l); appendFileSync(`${dir}/check.log`, l + "\n"); };
const secs = Number(process.argv[2] ?? 20), port = process.env.PORT ?? "9351";
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const errors: string[] = [];
async function cdp(url: string) {
  const ws = new WebSocket(url); let id = 0; const wait = new Map<number, (v: any) => void>();
  ws.onmessage = (m) => {
    const d = JSON.parse(String(m.data));
    if (d.method === "Runtime.exceptionThrown") errors.push("exception: " + (d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text));
    if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") errors.push("console.error: " + d.params.args.map((a: any) => a.value ?? a.description).join(" "));
    if (d.method === "Log.entryAdded" && d.params.entry.level === "error" && d.params.entry.url?.startsWith("chrome-extension")) errors.push("log: " + d.params.entry.text);
    wait.get(d.id)?.(d);
  };
  await new Promise((r) => (ws.onopen = r));
  return (method: string, params = {}) => new Promise<any>((r) => { wait.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
}
let pages: any[] = [];
for (let i = 0; i < 60 && !pages.length; i++) {
  await sleep(1000);
  try { pages = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).filter((t: any) => t.type === "page" && t.url.includes("quran.com") && t.title.includes(process.env.TITLE ?? "Quran.com")); } catch {}
}
if (!pages.length) { say("page never loaded"); process.exit(1); }
await sleep(3000); // attach after load: evaluating during quran.com's redirect stalls the session
const page = await cdp(pages[0].webSocketDebuggerUrl);
await page("Runtime.enable"); await page("Log.enable");
const js = async (expression: string) => (await Promise.race([page("Runtime.evaluate", { expression, userGesture: true, returnByValue: true, awaitPromise: true }), sleep(5000).then(() => ({}))]) as any).result?.result?.value;
for (let i = 0; i < 40 && !(await js("!!document.querySelector('.qv-listen') && document.querySelectorAll('[data-word-location]').length > 20")); i++) await sleep(1000);
say("ready", await js("document.querySelectorAll('[data-word-location]').length + ' words, bar ' + !!document.querySelector('.qv-bar')"));
await js("document.querySelector('.qv-listen').click()");
for (let t = 1; t <= secs; t++) {
  await sleep(1000);
  say(t, await js("JSON.stringify([document.querySelector('.qv-listen')?.textContent, (document.querySelector('.qv-debug')?.textContent ?? '').split('\\n').slice(0, 2).join(' | '), document.querySelector('.qv-note:not([hidden])')?.textContent ?? ''])"));
  if (process.env.EVAL && t === Number(process.env.EVAL_AT ?? 5)) say("eval", JSON.stringify(await js(process.env.EVAL)));
  if ((process.env.SHOTS ?? "").split(",").includes(String(t))) {
    const shot = await page("Page.captureScreenshot", { format: "png" });
    await Bun.write(`${dir}/shot-${t}.png`, Buffer.from(shot.result.data, "base64"));
  }
}
say(errors.length ? `ERRORS (${errors.length}):\n  ` + [...new Set(errors)].join("\n  ") : "no console errors");
process.exit(0);
