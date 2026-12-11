// Loads the content script, which is Rust (crates/qv-ext): pointer, accuracy range, Listen bar,
// microphone, settings panel and the checker's marks all live there. A failure to load is reported,
// never swallowed.
import(chrome.runtime.getURL("engine/ext/qv_ext.js"))
  .then((m) => m.default({ module_or_path: chrome.runtime.getURL("engine/ext/qv_ext_bg.wasm") }).then(() => m.run()))
  .catch((e) => console.error("Quran Voice: the content script failed to start", e));
