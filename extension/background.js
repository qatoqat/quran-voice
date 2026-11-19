// The service worker's routing is Rust (crates/qv-ext, `Background`). MV3 needs the listener
// registered synchronously at startup, so it is registered here and each port is handed over once
// the WebAssembly module is ready. Failures are logged, never swallowed.
import init, { Background } from "./engine/ext/qv_ext.js";

const ready = init({ module_or_path: chrome.runtime.getURL("engine/ext/qv_ext_bg.wasm") }).then(() => new Background());
chrome.runtime.onConnect.addListener((port) => {
  ready.then((bg) => bg.connect(port)).catch((e) => console.error("Quran Voice background:", e));
});
