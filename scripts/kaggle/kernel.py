# Kaggle script kernel for quran-voice run B: finds the private input dataset and runs run.sh.
import glob, os, subprocess
run = min(glob.glob("/kaggle/input/**/run.sh", recursive=True), key=lambda p: p.count("/"))  # not the unpacked source's
subprocess.run(["bash", run, os.path.dirname(run)], check=True)
