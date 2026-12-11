# Features for the clean model, on the CPU: run-clean.sh in prep mode over PART of the folders in LIMIT.
import glob, os, subprocess
LIMIT, PART = "@LIMIT@", "@PART@"
run = min(glob.glob("/kaggle/input/**/run-clean.sh", recursive=True), key=lambda p: p.count("/"))
subprocess.run(["bash", run, os.path.dirname(run)], env=dict(os.environ, MODE="prep", SAVE="1", LIMIT=LIMIT, PART=PART), check=True)
