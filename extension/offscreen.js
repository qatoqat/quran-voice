// The engine host is Rust (crates/qv-web, `Offscreen`): it connects to the background, loads the
// models and runs them. The only JavaScript here imports the third-party Tilawa bundle on request.
import init, { Offscreen } from "./engine/qv/qv_web.js";

init({ module_or_path: chrome.runtime.getURL("engine/qv/qv_web_bg.wasm") })
  .then(() => { globalThis.qvEngine = new Offscreen((url) => import(url)); })
  .catch((e) => console.error("Quran Voice engine:", e));
