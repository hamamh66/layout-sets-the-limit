"""Search for free layouts: joint refinement of positions and phases from many starts.   python3 search_layouts.py [starts]"""
from core import *
from multiprocessing import Pool
import sys
def joint(mod,X,p,minsp,box,peak,w=None,step=1,scale=1.):
    n=len(X);w=1/mod.D if w is None else w;a,b=np.triu_indices(n,1);m=int(len(mod.g)**.5)
    sel=np.arange(m*m).reshape(m,m)[(m//2)%step::step,(m//2)%step::step].ravel();U=mod.U[sel]*scale;g=mod.g[sel];T=mod.T[:,sel];ar=np.arange(4)
    w=w*len(mod.g)/len(g) if step>1 else w
    def f(z):
        A=z[:2*n].reshape(n,2);P=np.exp(1j*z[2*n:].reshape(4,n));B=np.exp(-2j*np.pi*A@U.T);E=P@B;I=g*abs(E)**2
        s=1/I.max(1) if peak else (I*T).sum(1)/(I*I).sum(1);R=s[:,None]*I-T;v=((R*R).sum(1)*w).mean();W=R*(s*w)[:,None]
        if peak:W[ar,I.argmax(1)]-=(W*I).sum(1)*s
        V=W*g*E.conj();dp=-(P*(V@B.T)).imag;dx=2*np.pi*((P.T@V)*B).imag@U
        Y=A[a]-A[b];d=np.linalg.norm(Y,axis=1);c=np.minimum(d-minsp*1.005/scale,0);l=np.maximum(abs(A)-box*.998/scale,0)*np.sign(A)
        F=10*Y*(c/d)[:,None];np.add.at(dx,a,F);np.add.at(dx,b,-F)
        return v+5*(c@c+(l*l).sum()),np.r_[(dx+10*l).ravel(),dp.ravel()]
    r=minimize(f,np.r_[X.ravel()/scale,p.ravel()],jac=True,method='L-BFGS-B',options=dict(maxiter=350,ftol=1e-12))
    return r.x[:2*n].reshape(n,2)*scale,r.x[2*n:].reshape(4,n)
def design(q):
    n,f,seed=q;rng=np.random.default_rng([n,seed,len(f)]);mod=bench(16,f);box={7:1.6,19:2.2}[n];s=rng.uniform(.6,.88)
    X=lattice(n)*s+rng.normal(0,.12*s,(n,2));_,p=phases(mod,X,2,rng,False)
    X,p=joint(mod,X,p,.42,box,False);X,p=joint(mod,X,p,.42,box,True);v,p=phases(mod,X,2,rng,True,None,p)
    return (v if pdist(X).min()>=.42 and abs(X).max()<=box else 9.),n,f,X,p
if __name__=='__main__':
    k=int(sys.argv[1]) if len(sys.argv)>1 else 100;best={}
    with Pool() as P:
        for r in P.imap_unordered(design,[(n,f,s) for n in(7,19) for f in('cross','ring') for s in range(k)]):
            if r[1:3] not in best or r[0]<best[r[1:3]][0]:best[r[1:3]]=(r[0],r[3])
    for key,(v,X) in best.items():print(key,'%.4f'%v,X.round(4).tolist())
