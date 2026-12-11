import subprocess, sys, wave, json
import numpy as np
C, out = sys.argv[1], sys.argv[2]
for rec in ['Muhammad_Jibreel_64kbps', 'Khaalid_Abdullaah_al-Qahtaanee_192kbps', 'Ayman_Sowaid_64kbps']:
    parts, starts, t = [], [], 0
    for a in range(1, 22):
        pcm = subprocess.run(['ffmpeg', '-v', 'error', '-i', f'{C}/{rec}/002{a:03d}.mp3', '-f', 's16le', '-ac', '1', '-ar', '16000', '-'], capture_output=True, check=True).stdout
        x = np.frombuffer(pcm, dtype=np.int16)
        parts.append(x); starts.append(((2, a), t / 16000, (t + len(x)) / 16000)); t += len(x)
    y = np.concatenate(parts)
    w = wave.open(f'{out}/{rec}.wav', 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(y.tobytes()); w.close()
    json.dump(starts, open(f'{out}/{rec}.ayahs.json', 'w'))
    json.dump({'verses': []}, open(f'{out}/empty.json', 'w'))
    print(rec, len(y) / 16000)
