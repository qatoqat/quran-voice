# Kaggle script kernel for quran-voice run B: finds the private input dataset and runs run.sh.
import glob, os, subprocess
run = next(p for p in glob.glob("/kaggle/input/**/run.sh", recursive=True))
subprocess.run(["bash", run, os.path.dirname(run)], check=True)
