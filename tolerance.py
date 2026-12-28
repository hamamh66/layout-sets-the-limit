"""Best hexagon found, energy inside the masks and tolerance study. Writes tolerance.json.   python3 tolerance.py"""
from core import *
import json
rng=np.random.default_rng(5);L={(7,'cross'):.53893,(7,'ring'):.53802,(19,'cross'):.27208,(19,'ring'):.27077};out={}
for (n,f),lim in L.items():
    m=bench(16,f);r=[]
    for s in (np.arange(.6,1.05,.025) if n==7 else np.arange(.6,.9,.02)):
        v,p=phases(m,lattice(n)*s,25 if n==7 else 15,rng);r.append((v,s,p))
    v,s,p=min(r,key=lambda t:t[0]);z=json.load(open(f'witness_{f}{n}.json'))['designs']['free layout'];X=np.array(z['x'])/1e6;q=np.array(z['p'])/1e6
    def energy(X,p):I=abs(np.exp(1j*p)@np.exp(-2j*np.pi*X@m.U.T))**2*m.g;return float(((I*m.T).sum(1)/I.sum(1)).mean())
    d=dict(hexagon_found=float(v),pitch=float(s),energy_hexagon=energy(lattice(n)*s,p),energy_free=energy(X,q),tolerance=[])
    for ph,po,pw in((.05,.005,.02),(.1,.01,.05),(.2,.02,.1)):
        e=[]
        for _ in range(5000):
            A=np.sqrt(np.clip(1+rng.normal(0,pw,n),0,None))*np.exp(1j*(q+rng.normal(0,ph,q.shape)));I=abs(A@np.exp(-2j*np.pi*(X+rng.normal(0,po,X.shape))@m.U.T))**2*m.g
            I/=I.max(1)[:,None];e.append((((I-m.T)**2).sum(1)/m.D).mean())
        e=np.array(e);d['tolerance'].append([ph,po,pw,float(e.mean()),float((e<lim).mean())])
    out[f'{f} {n}']=d;print(n,f,d,flush=True)
json.dump(out,open('tolerance.json','w'),indent=1)
