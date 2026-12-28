"""Direct zero-angle comparison and mean in-mask fraction. H. Hamam."""
import json
from core import bench,lattice,phases,np
def fraction(m,X,p):
    I=abs(np.exp(1j*p)@np.exp(-2j*np.pi*X@m.U.T))**2*m.g
    return float(np.mean((I*m.T).sum(1)/I.sum(1)))
if __name__=='__main__':
    out={}
    for n in (7,19):
        for f in ('cross','ring'):
            m=bench(16,f)
            z=json.load(open(f'witness_{f}{n}.json'))['designs']['free layout']
            free=fraction(m,np.array(z['x'])/1e6,np.array(z['p'])/1e6)
            best=np.inf
            for k in range(42,161 if n==7 else 111,2):
                X=lattice(n)*(k/100)
                v,p=phases(m,X,16,np.random.default_rng([n,k]),True,None)
                if v<best:
                    best=v
                    out[f'{f}{n}']=dict(error=float(v),pitch=k/100,hex_fraction=fraction(m,X,p),free_fraction=free,phases=p.tolist())
            print(n,f,best,free,out[f'{f}{n}']['hex_fraction'],flush=True)
    json.dump(out,open('reference.json','w'),indent=2)
