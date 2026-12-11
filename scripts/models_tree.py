#!/usr/bin/env python3
"""Print the model lineage trees from models.toml (std-only). Usage: models_tree.py [models.toml] [--long]"""
import os, sys, tomllib

args = [a for a in sys.argv[1:] if not a.startswith("--")]
path = args[0] if args else os.path.join(os.path.dirname(__file__), "..", "models.toml")
long = "--long" in sys.argv
with open(path, "rb") as f:
    reg = tomllib.load(f)

models = reg.get("model", [])
by_name = {m["name"]: m for m in models}
kids, runtimes = {}, {}
for m in models:
    kids.setdefault(m["parent"] if m["parent"] in by_name else "", []).append(m)
for r in reg.get("runtime", []):
    runtimes.setdefault(r["weights"], []).append(r)

def tag(m):
    loc = m["location"]
    t = "A" if loc.startswith("release:") else "S" if loc == "scratch" else "I" if loc.startswith("installed:") else ""
    return f"[{t}] " if t else ""

def show(m, pre, last):
    old = f" = {m['old_name']}" if m["old_name"] != m["name"] else ""
    line = f"{pre}{'`- ' if last else '|- '}{tag(m)}{m['name']}{old} {m['md5']}  {m['status']}"
    print(line if not long else f"{line}\n{pre}{'   ' if last else '|  '}   {m['recipe']}")
    sub = pre + ("   " if last else "|  ")
    rs = runtimes.get(m["name"], [])
    for r in rs:
        print(f"{sub}{'*  '}{r['name']} ({r['old_name']}): {r['means']}")
    cs = kids.get(m["name"], [])
    for i, c in enumerate(cs):
        show(c, sub, i == len(cs) - 1)

print("[A] archived (release:archive-pre-gb)  [S] temporary scratch only  [I] installed  * runtime config\n")
for root in kids.get("", []):
    show(root, "", True)
    print()
