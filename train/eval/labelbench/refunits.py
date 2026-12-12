"""Python port of qv-text Reference::span_units (crates/qv-text/src/reference.rs) over data/ref-clean.json."""
import json, os
_V = {"A": "a", "I": "i", "U": "u"}
UNITS = ["_", "'", "b", "t", "th", "j", "H", "kh", "d", "dh", "r", "z", "s", "sh", "S", "D", "T", "Z",
         "E", "g", "f", "q", "k", "l", "m", "n", "h", "w", "y", "a", "i", "u", "A", "I", "U", "N"]
class Ref:
    def __init__(self, path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data/ref-clean.json")):
        r = json.load(open(path)); self.w = {}
        for w in r["words"]:
            k = (int(w["surah"]), int(w["ayah"]))
            self.w.setdefault(k, []).append({x: (json.loads(w[x]) if isinstance(w[x], str) else w[x]) for x in ("start", "connected", "pause")})
    def span(self, s, a, b):
        out = []
        for ay in range(a, b + 1):
            ws = self.w.get((s, ay))
            if ws is None: return None
            for i, w in enumerate(ws):
                first, last = i == 0, i + 1 == len(ws)
                if first and last: u = w["start"][:len(w["start"]) - len(w["connected"])] + w["pause"]
                elif first: u = list(w["start"])
                elif last: u = list(w["pause"])
                else: u = list(w["connected"])
                if i + 1 < len(ws) and len(ws[i + 1]["start"]) > len(ws[i + 1]["connected"]) and u:
                    n = UNITS[u[-1]]; u[-1] = UNITS.index(_V.get(n, n))
                for x in u:
                    if not out or out[-1] != x: out.append(x)
        return out
def edit(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]
