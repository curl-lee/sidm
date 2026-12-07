from pathlib import Path
import csv
from .capture_numerical import incoming_quadrature
from .capture_analytic import local_number
from sidm.paths import run_root
D=run_root('microscopic')/'results'
rows=[]
for a in [.1,.2,.5,1.,2.,5.,10.]:
 row={'a':a,'analytic':local_number(a)}
 for na in [40,80,160,320,640]:
  row[f'angle_{na}']=incoming_quadrature(a,n=192,nangle=na)
 row['relative_error']=row['angle_640']/row['analytic']-1
 rows.append(row)
with (D/'angular_convergence.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(D/'quadrature_table.tex').write_text('\n'.join(f"{r['a']:.1f} & {r['analytic']:.6g} & {r['angle_640']:.6g} & {r['relative_error']:.2e} \\\\" for r in rows)+'\n')
print(rows)
