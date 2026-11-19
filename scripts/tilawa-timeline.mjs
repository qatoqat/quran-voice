// Tilawa's position timeline for each recording, written beside it as <name>.tilawa.json: the teacher
// labels `qv enroll` uses for pages our own model cannot follow yet. Tilawa (github.com/yazinsai/tilawa:
// MIT code, CC BY 4.0 weights) is installed in data/compare/tilawa (`bun install` there).
// Usage: bun scripts/tilawa-timeline.mjs <wav>...
import { writeFileSync } from "node:fs";

const base = new URL("../data/compare/tilawa/", import.meta.url).pathname;
const { createTilawa, readWav } = await import(Bun.resolveSync("@tilawa/core/node", base));
const tilawa = await createTilawa({ cacheDir: base + "cache" });
for (const f of process.argv.slice(2)) {
  try {
    const { samples, sampleRate } = await readWav(f);
    const session = tilawa.startFreeRecitation();
    const timeline = [];
    session.subscribe((e) => {
      if (e.type !== "position") return;
      const w = e.observed?.[0]?.word;
      timeline.push({ t: e.timeMs / 1000, state: e.state, surah: w?.surah ?? 0, ayah: w?.ayah ?? 0, word: w?.word ?? 0 });
    });
    for (let i = 0; i < samples.length; i += 4800) session.pushAudio(samples.subarray(i, i + 4800), sampleRate);
    await session.end();
    session.dispose();
    const out = f.replace(/\.wav$/i, "") + ".tilawa.json";
    writeFileSync(out, JSON.stringify(timeline));
    console.log(`${out}: ${timeline.length} events, ${(samples.length / sampleRate).toFixed(0)} s`);
  } catch (e) {
    console.error(`${f}: ${e?.stack ?? e}`);
    process.exitCode = 1;
  }
}
await tilawa.dispose();
