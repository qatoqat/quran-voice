# Model names and registry

Every model in the lineage that still exists or is archived is listed in [`models.toml`](../models.toml)
at the repo root. The lineage trees are printed from that file, so it is the only place to edit:

```
python3 scripts/models_tree.py           # one line per model
python3 scripts/models_tree.py --long    # plus the recipe
```

`scripts/models_tree.py` uses only the standard library (`tomllib`, Python 3.11+). Markers: `[A]` archived in the
`archive-pre-gb` release, `[S]` only in a temporary session scratch dir (outside the repo, not archived, may be cleared), `[I]` installed in the listener's data dir, `*` a runtime
configuration of the weights above it.

## The naming scheme

```
weights/changes@where:runtime
```

- **weights**: the base weights, in lower case: `gb`, `ha`, `hb`, `v5`, `v8d-avg`, `davg`, `e`, `f`. A model that
  had its own lineage name keeps it (lower-cased, without the dash in run letters: G-B is `gb`).
- **/changes**: training changes on top of the base, with `+` joining features: `gb/fsync`, `gb/fsync+kd`. Weight
  edits that need no training also go here (`gb/b2` = gb with blank offset +2.0 baked in).
- **@where**: only when the change was not trained on this CPU: `gb/fsync@t4` (Kaggle T4), `gb/fsync@t4-12k`
  (T4, 12k steps). Base weights do not carry it, even when they were trained on a GPU.
- **:runtime**: how the weights are run, with no change to them: `:c8` / `:c4` (chunk-8 / chunk-4 blocks),
  `:r0` / `:r1` / `:r2` (frame-sync, band R), `:s4r3` (sliding end, chunk-4 grid, lookahead 3), `:h4` (s4r3 for 12
  frames after a pause, c8 otherwise).

Runtime configurations share one md5 and are listed under `[[runtime]]` in `models.toml`.

## Old names

| Old | New |
|---|---|
| G-B | `gb` |
| A1 | `gb:c8` |
| A2 | `gb:c4` |
| S4R3 | `gb:s4r3` |
| H4 | `gb:h4` |
| X6 | `gb/fsync` |
| X6R0 | `gb/fsync:r0` |
| X6R1 | `gb/fsync:r1` |
| X7 | `gb/fsync+kd` |
| X7R1 | `gb/fsync+kd:r1` |
| a1 / a1R0 | `gb/fsync@t4` / `gb/fsync@t4:r0` |
| a2 / a2R1 | `gb/fsync@t4-12k` / `gb/fsync@t4-12k:r1` |
| H-A, H-B | `ha`, `hb` |
| models/g-b, models/h-a, models/h-b (installed) | `gb/b2`, `ha/b2`, `hb/b2` |
| G-A | `ga` |
| run F, run E, run D | `f`, `e`, `d` |
| davg, v8d-avg, v8a-avg, v5 (= v5f-avg), ... | unchanged |

## Registry fields

| Field | Meaning |
|---|---|
| `name` | new-scheme name |
| `old_name` | the name used in run dirs, logs and docs/DESIGN.md |
| `parent` | new-scheme name of the init weights (`""` for a root; for blends, the first input) |
| `md5` | first 8 hex of the md5 of `model.bpk` (`model.qvw` for the qv-nn / qv-gpu models) |
| `trainer` | `burn` (qv train, CPU or CUDA), `qv-nn` (std-only CPU trainer), `qv-gpu` (CUDA trainer) |
| `data`, `recipe` | what it was trained on and what changed against the parent |
| `date` | when the weights were made |
| `status` | outcome |
| `location` | repo-relative path (runs/ is local and git-ignored), `release:archive-pre-gb`, `installed:<dir>` (the listener's data dir) or `scratch` (only in a temporary session scratch dir, outside the repo; may be cleared) |
| `local`, `copies` | where an archived model also lives locally; byte-identical copies |

## The pre-G-B archive

The `archive-pre-gb` release holds gb's ancestors and the best side branches before it, one `<name>.tar.gz` each
(v3, v5, v6d-avg, v8a-avg, v8c-avg, v8d-avg, davg, e, f, a25) with `SHA256SUMS` and `manifest.txt`. Each archive has
`model.bpk`, `config.json`, `norm.json`, a README (names, parent and parent md5, recipe, recorded scores, date,
status) and, where one exists, a cleaned training log: absolute paths replaced by `<local>`, reference/hypothesis unit
lines dropped. All of them are trained on public data only.
