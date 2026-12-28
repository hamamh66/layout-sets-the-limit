"""Floating-point results quoted in the paper (no certificate). Writes numerics.json.   python3 numerics.py"""
from core import *
from multiprocessing import Pool
import json,os
D={(n,f):json.load(open(f'witness_{f}{n}.json'))['designs']['free layout'] for n in(7,19) for f in('cross','ring')} if __name__=='__main__' else None
RANGE={7:np.arange(8,32.1,.75),19:np.arange(8,20.6,.5)}
def fine(q):
    k,f,n,h,s,a=q;return q,float(lower(bench(h,f),lattice(n,np.radians(a))*s)[0])
def refit(q):
    k,f,n,h,z=q;X=np.array(z['x'])/1e6;p=np.array(z['p'])/1e6;return q[:4],float(phases(bench(h,f),X,8,np.random.default_rng(1),True,None,p)[0])
def crop(q):
    k,n,w,tag,s=q;m=published(w);u=np.full(4,1/65025.)
    X=lattice(n)*s if tag=='hexagon' else np.loadtxt(f'fig{n}.csv',delimiter=',')*s
    v=phases(m,X,12,np.random.default_rng([n,w,int(s*1000)]),True,u,step=4)[0]*1e3
    return q,[float(v),float(lower(m,X,u)[0]*1e3) if tag=='hexagon' else None]
def go(q):return {'fine':fine,'refit':refit,'crop':crop}[q[0]](q)
if __name__=='__main__':
    J=[('fine',f,n,h,round(float(s),3),a) for f in('cross','ring') for n,S in((7,np.arange(.74,1.12,.04)),(19,np.arange(.66,.87,.02))) for h in(32,64) for s in S for a in(0,7.5,15)]
    J+=[('refit',f,n,h,z) for (n,f),z in D.items() for h in(32,64)]
    J+=[('crop',n,w,'hexagon',float(s)) for n in(7,19) for w in(4,6,8) for s in RANGE[n]]
    J+=[('crop',n,w,'figure',round(float(s),2)) for n in(7,19) for w in(4,6,8) for s in np.arange(.5,1.3,.05)]
    with Pool(os.cpu_count()) as P:R=P.map(go,J,chunksize=2)
    out={'fine':{},'crop':{}}
    for f in('cross','ring'):
        for n in(7,19):
            for h in(32,64):
                lo=min(v for q,v in R if q[0]=='fine' and q[1:4]==(f,n,h));up=[v for q,v in R if q[0]=='refit' and q[1:4]==(f,n,h)][0]
                out['fine'][f'{f} {n} {2*h+1}']=[lo,up];print(f,n,2*h+1,'hexagon >= %.4f  free layout %.4f'%(lo,up))
    for n in(7,19):
        for w in(4,6,8):
            H=[(v,q[4]) for q,v in R if q[0]=='crop' and q[1:4]==(n,w,'hexagon')];F=[(v[0],q[4]) for q,v in R if q[0]=='crop' and q[1:4]==(n,w,'figure')]
            a=min((v[0],s) for v,s in H);b=min((v[1],s) for v,s in H);c=min(F);out['crop'][f'{n} {w}']=dict(hexagon=a,bound=b,figure=c);print(n,w,'hexagon',a,'bound',b,'figure',c)
    json.dump(out,open('numerics.json','w'),indent=1)
