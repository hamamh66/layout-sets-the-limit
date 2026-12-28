"""Matched nearest-neighbor spacing scan. H. Hamam."""
from core import *
from multiprocessing import Pool
import csv
def task(t):
 n,w,j=t; d=2*w+j*.75; model=published(w);weights=np.full(4,1/65025)
 out=[]
 for label,coords in [('hex',lattice(n)),('figure',np.loadtxt(f'fig{n}.csv',delimiter=','))]:
  X=coords*(d/pdist(coords).min())
  assert pdist(X).min()>=2*w-1e-8 and abs(X).max()+w<=128
  cost,_=phases(model,X,12,np.random.default_rng([n,w,j]),True,weights,step=4)
  lb=lower(model,X,weights)[0] if label=='hex' else None
  out.append(cost*1000)
  if label=='hex': bound=lb*1000
 return n,w,d,*out,bound
if __name__=='__main__':
 with Pool(2) as pool,open('spacing.csv','w',newline='') as f:
  writer=csv.writer(f);writer.writerow(['N','waist','minimum_distance','hex','figure','hex_bound'])
  for row in pool.imap(task,[(n,w,j) for n in (7,19) for w in (4,6,8) for j in range(16)]):
   writer.writerow(row);f.flush()
