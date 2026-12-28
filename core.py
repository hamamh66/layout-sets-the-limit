"""Shared tools: feasible phases, layouts and normalization-free lower bounds (floating point)."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist
def lattice(n,ang=0):
    m={7:1,19:2}[n];H=np.array([(i+j/2,j*3**.5/2) for i in range(-m,m+1) for j in range(-m,m+1) if abs(i+j)<=m])
    c,s=np.cos(ang),np.sin(ang);return H@np.array([[c,s],[-s,c]])
class Model:
    def __init__(s,half,span,env,masks):   # grid -half..half scaled by span/half
        q=np.arange(-half,half+1)*span/half;x,y=np.meshgrid(q,q);s.U=np.c_[x.ravel(),y.ravel()];s.g=env((s.U**2).sum(1))
        s.T=masks(x,y).reshape(4,-1).astype(float);s.D=s.T.sum(1)
def bench(half=16,fam='cross'):
    e=1e-9
    def masks(x,y):
        h=(abs(y)<=.1+e)&(abs(x)<=.6+e);v=h.T;r=np.hypot(x,y)
        return np.array([r<=.16+e,h,v,(h|v) if fam=='cross' else abs(r-.45)<=.1+e])
    return Model(half,1.,lambda r:np.exp(-r/1.21),masks)
def published(w):                            # analytic reconstruction, 1/1024 frequency step, symmetric 255-sample crop
    def masks(x,y):
        x=x*1024;y=y*1024;h=(abs(y)<7.5)&(abs(x)<24.5);return np.array([x*x+y*y<49.5,h,h.T,h|h.T])
    return Model(127,127/1024,lambda r:np.exp(-2*np.pi**2*w*w*r),masks)
def lower(mod,X,weights=None,Y0=None,rank=5,it=250,seed=0):
    """min over phases AND gains of mean_t w_t||a I-T||^2; returned value is a dual bound after a feasibility shift"""
    n=len(X);w=1/mod.D if weights is None else weights
    i,j=np.triu_indices(n,1);d=np.round(X[i]-X[j],9);d=np.where((d[:,:1]<0)|((d[:,:1]==0)&(d[:,1:]<0)),-d,d)
    u,idx=np.unique(d,axis=0,return_inverse=True);idx=idx.ravel();C=np.cos(2*np.pi*u@mod.U.T);g=mod.g;T=mod.T
    S=np.zeros((len(u),len(i)));S[idx,np.arange(len(i))]=1
    def fun(z,last=False):
        A=z.reshape(4,n,-1);b=np.linalg.norm(A,axis=2,keepdims=True);Y=A/b;W=Y@Y.transpose(0,2,1)
        I=(n+2*(W[:,i,j]@S.T)@C)*g;t=(I*T).sum(1)/(I*I).sum(1);R=t[:,None]*I-T
        q=(R*g)@C.T;M=np.zeros((4,n,n));M[:,i,j]=M[:,j,i]=q[:,idx];M+=np.eye(n)*(R@g)[:,None,None]
        Z=M@Y;L=(Z*Y).sum(2)
        if last:return R,L,M,Y
        return ((R*R).sum(1)*w).mean(),((Z-Y*L[:,:,None])/b*(t*w)[:,None,None]).ravel()
    r=minimize(fun,(np.random.default_rng(seed).normal(size=4*n*rank) if Y0 is None else Y0.ravel()),jac=True,method='L-BFGS-B',options=dict(maxiter=it,ftol=1e-13,gtol=1e-10))
    R,L,M,Y=fun(r.x,True);h=C@g;H=np.zeros((n,n));H[i,j]=H[j,i]=h[idx];H+=np.eye(n)*g.sum()
    tot=0
    for k in range(4):
        dm=L[k]-L[k].mean();lo,hi=0.,1.
        while np.linalg.eigvalsh(M[k]+hi*H-np.diag(dm))[0]<=0:hi*=2
        for _ in range(50):
            c=(lo+hi)/2
            if np.linalg.eigvalsh(M[k]+c*H-np.diag(dm))[0]>0:hi=c
            else:lo=c
        rr=R[k]+hi;tot+=(-2*rr@T[k]-rr@rr)*w[k]
    return tot/4,r.fun,Y
def phases(mod,X,starts,rng,peak=True,weights=None,P0=None,step=1):
    n=len(X);w=1/mod.D if weights is None else weights;C=np.exp(-2j*np.pi*X@mod.U.T);g=mod.g;T=mod.T
    sel=np.arange(len(g))
    if step>1:
        m=int(len(g)**.5);sel=np.arange(m*m).reshape(m,m)[(m//2)%step::step,(m//2)%step::step].ravel()
    c,gg,TT=C[:,sel],g[sel],T[:,sel];best=np.full(4,np.inf);bp=np.zeros((4,n));ar=np.arange(4)
    def f(z):
        P=np.exp(1j*z.reshape(4,n));E=P@c;I=abs(E)**2*gg
        s=1/I.max(1) if peak else (I*TT).sum(1)/(I*I).sum(1);R=s[:,None]*I-TT;W=R*s[:,None]
        if peak:W[ar,I.argmax(1)]-=(W*I).sum(1)*s
        return ((R*R).sum(1)*w).sum(),(-4*w[:,None]*(P*((W*gg*E.conj())@c.T)).imag).ravel()
    for a in range(starts):
        z=P0.ravel() if a==0 and P0 is not None else rng.uniform(-np.pi,np.pi,4*n)
        p=minimize(f,z,jac=True,method='L-BFGS-B',options=dict(maxiter=250)).x.reshape(4,n)
        I=abs(np.exp(1j*p)@C)**2*g;s=1/I.max(1) if peak else (I*T).sum(1)/(I*I).sum(1)
        v=((s[:,None]*I-T)**2).sum(1)*w;m=v<best;best[m]=v[m];bp[m]=p[m]
    return best.mean(),bp
