"""Independent rounded-CSV, augmented-system replay of MAT-based scores."""
import csv,io,json
import argparse
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("archive")
p.add_argument("reference_json")
a = p.parse_args()
from zipfile import ZipFile
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as sw
with ZipFile(a.archive) as z:
 rows=list(csv.reader(io.StringIO(z.read('CascadedTanksFiles/dataBenchmark.csv').decode('utf8'))))
assert rows[0][:5]==['uEst','uVal','yEst','yVal','Ts'] and rows[1][4]=='4'
ue,ut,ye,yt=np.asarray([r[:4] for r in rows[1:] if r],dtype=float).T
assert len(ue)==len(ut)==1024 
res=json.load(open(a.reference_json))
for mode, ny, nu in (('ar',8,0),('fir',0,32),('arx',8,32)):
 D=np.column_stack(([sw(ye,ny)[32-ny:-1]] if ny else [])+([sw(ue,nu)[32-nu:-1]] if nu else []))
 center=D.mean(axis=0); sd=D.std(axis=0)
 X=(D-center)/sd; target=ye[32:]
 b=np.linalg.lstsq(np.vstack((X,np.eye(X.shape[1]))),np.r_[target-target.mean(),np.zeros(X.shape[1])],rcond=None)[0]
 for tag,u in [('recorded_action',ut),('shifted_action',np.r_[ut[:50],ut[767:],ut[50:767]])]:
  output=list(yt[:50])
  for k in range(50,len(yt)):
   x=np.r_[output[k-ny:k] if ny else [],u[k-nu:k] if nu else []]
   output.append(target.mean()+np.dot((x-center)/sd,b))
  rmse=np.mean((np.asarray(output[50:])-yt[50:])**2)**.5
  frozen=res['models'][mode][tag]
  print(mode,tag,round(rmse,7),'original',frozen['rmse_v'])
  assert abs(rmse-frozen['rmse_v']) < .002
  assert abs(output[50]-frozen['first_forecast_v']) < .002
