"""make-pro.py SRC OUT: whole Commons recordings -> 16 kHz mono WAV (format change only) + item JSON listing every ayah read."""
import json, os, re, subprocess, sys
S, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
H = os.path.dirname(os.path.abspath(__file__))
AN = {"الأخلاص": 112, "البلد": 90, "البينة": 98, "التكاثر": 102, "التين": 95, "الزلزلة": 99, "الشرح": 94, "الشمس": 91, "الضحى": 93,
      "العاديات": 100, "العصر": 103, "العلق": 96, "الفاتحة": 1, "الفلق": 113, "الفيل": 105, "القارعة": 101, "القدر": 97, "الكا": 109,
      "الكوثر": 108, "الليل": 92, "الماعون": 107, "المسد": 111, "النّاس": 114, "النّصر": 110, "الهمزة": 104, "قريش": 106}
ref = json.load(open("/home/user/quran-voice/data/ref-clean.json"))
def n_ayahs(s):
    import importlib.util
    return max(a for (x, a) in nw if x == s)
spec = __import__("importlib.util").util.spec_from_file_location("ce", "/home/user/quran-voice/train/eval/clean_eval.py")
ce = __import__("importlib.util").util.module_from_spec(spec); spec.loader.exec_module(ce); nw = ce.load_ref("/home/user/quran-voice/data/ref-clean.json")
log = {x["name"]: x for x in json.load(open(f"{S}/fetch-log.json")) if x["ok"]}
aq = json.load(open(f"{H}/pro-src/aaqib-pick.json"))
for name, x in sorted(log.items()):
    if name.startswith("aaqib"):
        t = aq[int(name[6:8])]["title"]
        if t.startswith("Live"): s, a0, a1 = 12, 1, 22
        else: s = int(re.match(r"Chapter (\d+)", t)[1]); a0, a1 = 1, n_ayahs(s)
        reader = "AaqibAzeez"
    else:
        t = x["title"]; s = next(v for k, v in AN.items() if k in t); a0, a1 = 1, n_ayahs(s); reader = "Anasskoko"
    it = f"{reader}-{name.split('.')[0]}"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{S}/{name}", "-vn", "-ac", "1", "-ar", "16000", f"{O}/{it}.wav"], check=True)
    json.dump({"kind": "pro", "reader": f"{reader}-{it}", "source": t, "spans": [[s, a, 0.0, 0.0] for a in range(a0, a1 + 1)], "omit": {}}, open(f"{O}/{it}.json", "w"), ensure_ascii=False)
    print(it, s, a0, a1, t)
