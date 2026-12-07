"""Compare recalculated products with published arrays and tables, excluding wall time."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
GROUPS={"phase1/capture":("microscopic","results"),"phase1/occupation":("occupation","results"),
        "phase1/derivation":("derivation","results"),"phase2":("phase2","data"),"phase3":("phase3","data")}

def compare(reference, candidate):
    largest=0.
    def arrays(a,b):
        nonlocal largest
        a=np.asarray(a);b=np.asarray(b)
        if a.shape!=b.shape:
            raise AssertionError("shape mismatch")
        if a.dtype.kind in "iufcb" and b.dtype.kind in "iufcb":
            np.testing.assert_allclose(a,b,rtol=2e-9,atol=5e-11,equal_nan=True)
            z=np.isfinite(a)&np.isfinite(b)
            if z.any():
                largest=max(largest,float(np.max(np.abs(a[z].astype(float)-b[z].astype(float)))))
        else:
            np.testing.assert_array_equal(a,b)
    def values(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:
                if k!="seconds": values(a[k],b[k])
        elif isinstance(a,list) and a and isinstance(a[0],(list,dict)):
            assert len(a)==len(b)
            for v,w in zip(a,b):values(v,w)
        else: arrays(a,b)
    if reference.suffix==".npz":
        with np.load(reference,allow_pickle=False) as a,np.load(candidate,allow_pickle=False) as b:
            assert set(a.files)==set(b.files)
            for k in a.files:
                if k=="metadata":values(json.loads(str(a[k])),json.loads(str(b[k])))
                else: arrays(a[k],b[k])
    elif reference.suffix==".csv":
        with reference.open() as af,candidate.open() as bf:
            ar,br=list(csv.reader(af)),list(csv.reader(bf))
        assert ar[0]==br[0] and len(ar)==len(br)
        for col in range(len(ar[0])):
            a=[r[col] for r in ar[1:]];b=[r[col] for r in br[1:]]
            try:a1,b1=np.array(a,float),np.array(b,float)
            except ValueError:arrays(a,b)
            else:arrays(a1,b1)
    elif reference.suffix==".json":values(json.loads(reference.read_text()),json.loads(candidate.read_text()))
    elif reference.suffix==".tex":
        def read_table(path):
            return [[float(value) for value in line.rstrip().rstrip(chr(92)).split("&")]
                    for line in path.read_text().splitlines() if line.strip()]
        arrays(read_table(reference),read_table(candidate))
    else:assert reference.read_bytes()==candidate.read_bytes()
    return largest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("runs"),help="root of completed full runs")
    p.add_argument("--summary",type=Path)
    args=p.parse_args()
    results={}
    for tag,(folder,sub) in GROUPS.items():
        n=0;largest=0.
        for ref in sorted((ROOT/"data/reference_results"/tag).glob("*")):
            if not ref.is_file():continue
            try:diff=compare(ref,args.output/folder/sub/ref.name)
            except Exception as exc:raise RuntimeError(f"comparison failed: {tag}/{ref.name}") from exc
            largest=max(largest,diff);n+=1
        results[tag]=dict(products=n,maximum_absolute_numeric_difference=largest)
    print(json.dumps(results,indent=2))
    if args.summary:args.summary.write_text(json.dumps(results,indent=2)+"\n")
if __name__=="__main__":
    main()
