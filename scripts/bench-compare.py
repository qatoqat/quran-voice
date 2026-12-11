#!/usr/bin/env -S python3 -I
# Compares two models' `qv bench-amateur --tsv` rows reading by reading, or reports one model alone:
#   python3 -I scripts/bench-compare.py A.tsv [B.tsv]
# Frame-weighted ayah-correct and wrong-locked over the readings both files contain (same shard, run and
# draw) for A, B and B-A, with 95% intervals from a cluster bootstrap: each shard's ayah runs are
# resampled with all their draws together, since a run's draws share its ayahs and are not independent
# readings (single clips of one ayah are one run). A reading both files name must be the same audio (its
# fingerprint hashes the samples and truth); if any is not, it lists them and compares nothing.
import random
import sys
from collections import Counter, defaultdict

RESAMPLES = 10_000
SEED = 1
COLS = ("frames", "correct", "wrong_locked")
SAME = ("fingerprint", "clips")


def load(path):
    with open(path) as f:
        head, *rows = (line.rstrip("\n").split("\t") for line in f if line.strip())
    if missing := [c for c in ("shard", "run", "first_ayah", "draw", *COLS, *SAME) if c not in head]:
        sys.exit(f"{path}: no {', '.join(missing)} column (written by an older qv?)")
    out = {}
    for r in (dict(zip(head, x)) for x in rows):
        k = (r["shard"], r["run"], r["draw"])
        if k in out:
            sys.exit(f"{path}: {k[0]} {k[1]} draw {k[2]} twice")
        out[k] = r
    return out


def rates(sums, n):
    """[ayah-correct %, wrong-locked %] of each model, then B-A of each."""
    out = []
    for i in range(n):
        frames = max(sums[3 * i], 1)
        out += [100 * sums[3 * i + 1] / frames, 100 * sums[3 * i + 2] / frames]
    return out + [out[2] - out[0], out[3] - out[1]] if n == 2 else out


def interval(values):
    v = sorted(values)
    return v[round(0.025 * (len(v) - 1))], v[round(0.975 * (len(v) - 1))]


def main(paths):
    models = [load(p) for p in paths]
    n = len(models)
    keys = sorted(set.intersection(*(set(m) for m in models)))
    for name, path in zip("AB", paths):
        print(f"{name}  {path}")
    if n == 2:
        if other := [(k, cols) for k in keys if (cols := [c for c in SAME if models[0][k][c] != models[1][k][c]])]:
            sys.stdout.flush()
            for (shard, run, draw), cols in other:
                print(f"  {shard} {run} draw {draw}: other {', '.join(cols)}", file=sys.stderr)
            sys.exit(f"{len(other)} of the {len(keys)} readings both files name differ in audio (another --count, data or qv): not compared")
        only = [len(set(m) - set(keys)) for m in models]
        print(f"{len(keys)} readings in both; {only[0]} only in A, {only[1]} only in B")
    if not keys:
        sys.exit("no readings to compare")
    # A cluster per ayah run (shard, first ayah): frames, correct and wrong-locked frames of each model.
    clusters = defaultdict(lambda: [0] * 3 * n)
    for k in keys:
        c = clusters[(k[0], models[0][k]["first_ayah"])]
        for i, m in enumerate(models):
            for j, col in enumerate(COLS):
                c[3 * i + j] += int(m[k][col])
    shards = defaultdict(list)
    for (shard, _), c in sorted(clusters.items()):
        shards[shard].append(c)
    readings = Counter(k[0] for k in keys)
    readings["all"] = len(keys)
    runs = {s: len(cl) for s, cl in shards.items()} | {"all": len(clusters)}
    total = lambda cls: [sum(col) for col in zip(*cls)]
    point = {s: rates(total(cl), n) for s, cl in shards.items()}
    point["all"] = rates(total(clusters.values()), n)
    # Resampled within each shard, so every resample keeps the set's make-up.
    rng = random.Random(SEED)
    samples = defaultdict(list)
    for _ in range(RESAMPLES):
        sums = {s: total(rng.choices(cl, k=len(cl))) for s, cl in shards.items()}
        for s, x in sums.items():
            samples[s].append(rates(x, n))
        samples["all"].append(rates(total(sums.values()), n))
    print(f"95% intervals: {RESAMPLES} cluster-bootstrap resamples (seed {SEED}) of each shard's ayah runs")
    heads = ("A", "B", "B-A")[: 3 if n == 2 else 1]
    for mi, metric in enumerate(("ayah-correct %", "wrong-locked %")):
        print(f"\n{metric:<16}{'runs':>5}{'readings':>10}  " + "".join(f"{h:<22}" for h in heads).rstrip())
        for s in ["all", *shards]:
            cells = []
            for ci in range(len(heads)):
                lo, hi = interval(v[2 * ci + mi] for v in samples[s])
                f = "+.1f" if ci == 2 else ".1f"
                cells.append(f"{point[s][2 * ci + mi]:{f}} [{lo:{f}}, {hi:{f}}]".ljust(22))
            print(f"{s:<16}{runs[s]:>5}{readings[s]:>10}  " + "".join(cells).rstrip())


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: bench-compare.py A.tsv [B.tsv]")
    main(sys.argv[1:])
