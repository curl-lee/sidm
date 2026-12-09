"""Rebuild all seven reference PDFs in a separate directory from their archived TeX."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
ROOT=Path(__file__).resolve().parents[1]

def build(source: Path, output: Path):
    with TemporaryDirectory(prefix="sidm-tex-") as tmp:
        work=Path(tmp)
        env=dict(os.environ,BIBINPUTS=str(source.parent)+os.pathsep)
        engine=["xelatex","-interaction=nonstopmode","-halt-on-error","-output-directory="+tmp,source.name]
        def run(cmd,cwd):
            result=subprocess.run(cmd,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            if result.returncode:
                raise RuntimeError(f"{source.name}\n"+result.stdout[-3000:])
        run(engine,source.parent)
        run(["bibtex",source.stem],work)
        run(engine,source.parent)
        run(engine,source.parent)
        log=(work/(source.stem+".log")).read_text(errors="replace")
        if "There were undefined references" in log or "undefined citations" in log:
            raise ValueError(f"unresolved cross references in {source}")
        output.mkdir(parents=True,exist_ok=True)
        target=output/next(source.parent.glob("*.pdf")).name
        shutil.copyfile(work/(source.stem+".pdf"),target)
        print(target)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("runs/reports"))
    p.add_argument("--jobs",type=int,default=1)
    args=p.parse_args()
    sources=[*sorted((ROOT/"reports/reference/phase1").glob("*/main.tex")),
             *sorted((ROOT/"reports/reference/phase2").glob("*.tex")),*sorted((ROOT/"reports/reference/phase3").glob("*.tex")), ROOT/"reports/reference/unified/main.tex"]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda source:build(source,args.output),sources))
if __name__=="__main__":
    main()
