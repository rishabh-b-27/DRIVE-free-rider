"""Default regenerates results from logs. --train rebuilds experiment from source."""
import sys,subprocess,tempfile,shutil,os
from pathlib import Path
base=Path(__file__).resolve().parent
os.chdir(base)
os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
def execute(*args,cwd=base):
    subprocess.run([sys.executable,*args],check=True,cwd=cwd)
if '--train' in sys.argv:
    execute('fetch.py')
    with tempfile.TemporaryDirectory() as d:
        execute('-m','train','DRIVE','Matrix-IPD','-e','20','-s','1','-o',d,cwd=base/'upstream')
        shutil.copyfile(next(Path(d).rglob('results.json')),base/'cli_smoke.json')
    execute('run.py')
execute('analyze.py')
