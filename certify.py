"""Exact checker. Hexagonal references of any orientation and any pitch that fits the aperture.
Only NumPy is needed. All decisions use integers and fractions.   python3 certify.py"""
import numpy as np, json, sys
from fractions import Fraction as F
from functools import lru_cache
if not __debug__: raise SystemExit('Assertions are required: do not use python -O')
S=10**9; U=10**6; PI=3141592654; ROOT=1732050808
def atan(x): return sum(F((-1)**k,(2*k+1)*x**(2*k+1)) for k in range(20))
_pi=16*atan(5)-4*atan(239)
assert PI-1<(_pi-F(1,10**23))*S<(_pi+F(1,10**23))*S<PI
assert (ROOT-1)**2<3*S*S<ROOT**2
a,b=np.meshgrid(np.arange(-16,17,dtype=np.int64),np.arange(-16,17,dtype=np.int64)); a=a.ravel(); b=b.ravel(); R=a*a+b*b
_h=(abs(a)<=9)&(abs(b)<=1); _v=(abs(b)<=9)&(abs(a)<=1)
MASKS={'cross':np.array([R<=6,_h,_v,_h|_v],dtype=np.int64),'ring':np.array([R<=6,_h,_v,(R>=32)&(R<=77)],dtype=np.int64)}
BOX={7:1600000,19:2200000}; SPACING=420000; PMAX={7:1660000,19:1140000}
def env(r):
    t=F(1); y=t
    for k in range(1,23): t*=F(-100*int(r),256*121*k); y+=t
    return int(S*y)
_g={r:env(r) for r in set(R.tolist())}; G=np.array([_g[r] for r in R.tolist()],dtype=np.int64)
def cos(z):
    k=(z+PI//2)//PI; z=z-k*PI
    assert abs(k).max()<60 and abs(z).max()<1571000000
    q=z*z//S; f=t=np.full_like(z,S)
    for u in range(1,13): t=((-t*q)//S)//(2*u*(2*u-1)); f=f+t
    return np.clip(f,-S,S)*(1-2*(k%2))                       # absolute error below 500/S
@lru_cache(None)
def base(n):
    """arguments of the cosines per unit of (p,q)=pitch*(cos,sin) of the orientation"""
    m={7:1,19:2}[n]; H=np.array([(2*i+j,j) for i in range(-m,m+1) for j in range(-m,m+1) if abs(i+j)<=m])
    D=(H[:,None]-H).reshape(-1,2); d,ix=np.unique(D,axis=0,return_inverse=True)
    s=F(sum(int(x)**2+3*int(y)**2 for x,y in D),4)            # sum of squared unit baselines over ordered pairs
    assert s=={7:84,19:1824}[n]
    def arr(f): return np.array([[int(f(int(x),int(y),int(i),int(j)))*PI//(16*S) for i,j in zip(a,b)] for x,y in d],dtype=np.int64)
    P=arr(lambda x,y,i,j:x*i*S+y*j*ROOT); Q=arr(lambda x,y,i,j:x*j*S-y*i*ROOT)
    return P,Q,ix.reshape(n,n),s
@lru_cache(64)
def corner(n,p,q):
    P,Q,ix,s=base(n); return cos((P*p+Q*q)//U)
def positive(M):
    z=1
    while M:
        p=M[0][0]
        if p<=0: return False
        M=[[(r[j]*p-r[0]*M[0][j])//z for j in range(1,len(M))] for r in M[1:]]; z=p
    return True
def allowance(n,h,w):
    s=base(n)[3]
    return F(500*int(abs(w).sum())*n*(n-1),S*U)+F(40*int((abs(w)*R).sum())*h*h,8*256*U**3)*s     # (2 pi)^2 < 40
def offset(T,w):
    assert G.min()>180000000
    r=w*(S//U)*S//G; out=F(0)
    for x,t in zip(r,T):
        out+=F(-sum(int(i)**2+2*int(i)*int(j)*S for i,j in zip(x,t))-int((200*(abs(x)+S+100)).sum()),4*int(t.sum())*S*S)
    return out
def cell(fam,n,p,q,h,w,diag):
    w=np.array(w,dtype=np.int64); T=MASKS[fam]; assert w.shape==T.shape and abs(w).max()<=U; ix=base(n)[2]
    for k in range(4):
        e=allowance(n,h,w[k])
        for c,(u,v) in enumerate(((p,q),(p+h,q),(p,q+h),(p+h,q+h))):
            d=diag[k][c]; assert len(d)==n and all(type(x) is int for x in d) and sum(d)>=e*S*U
            M=(corner(n,u,v)@w[k])[ix].tolist()
            assert M==[list(row) for row in zip(*M)]
            for i in range(n): M[i][i]-=d[i]
            assert positive(M)
    return offset(T,w)
def outside(n,p,q,h):
    """True only if no pitch in [SPACING,PMAX] with orientation 0 to 15 degrees meets the square"""
    return (p+h)**2+(q+h)**2<SPACING**2 or p*p+q*q>PMAX[n]**2 or 1000*q>268*(p+h)      # tan 15 deg < 0.268
def upper(fam,n,z):
    X=np.array(z['x'],dtype=np.int64); ph=np.array(z['p'],dtype=np.int64); T=MASKS[fam]
    assert X.shape==(n,2) and ph.shape==(4,n) and abs(ph).max()<=30*U and abs(X).max()<=BOX[n]
    i,j=np.triu_indices(n,1); d=X[i]-X[j]; assert ((d*d).sum(1)>=SPACING**2).all()
    Z=(d[:,0,None]*a+d[:,1,None]*b)*PI//(8*U); B=F(0); err=500*n*(n-1)*S+2*n*n*(S+500)
    for t,f in zip(T,ph):
        H=n*S+2*cos((f[i]-f[j])[:,None]*1000-Z).sum(0); J=[int(x)*int(y) for x,y in zip(H,G)]
        hi=max(J)+err; lo=max(J)-err; assert lo>0
        B+=F(sum((hi-x+err if m else abs(x)+err)**2 for m,x in zip(t,J)),4*int(t.sum())*lo**2)
    return B
START=160000
def verify(fam,n,data):
    # every admissible pitch: with spacing>=0.42 and all emitters in the box, pitch*k*cos(15 deg)<=box, k=1 or 2
    k=1 if n==7 else 2; assert F(PMAX[n]*k)*F(9659,10000)>BOX[n]    # cos 15 deg > 0.9659
    L=[]
    def walk(p,q,h):
        if outside(n,p,q,h): return
        key=f'{p},{q},{h}'
        if key in data: L.append(cell(fam,n,p,q,h,*data[key])); return
        assert h%2==0
        for x in (p,p+h//2):
            for y in (q,q+h//2): walk(x,y,h//2)
    for p in range(0,PMAX[n]+START,START):
        for q in range(0,480000,START): walk(p,q,START)
    return min(L),len(L)
if __name__=='__main__':
    for n in (7,19):
        for fam in ('cross','ring'):
            D=json.load(open(f'witness_{fam}{n}.json')); L,c=verify(fam,n,D['cells'])
            for name,z in D['designs'].items():
                V=upper(fam,n,z); print(f'N={n} family={fam} squares={c} hexagon>={(L*10**6//1)/10**6:.6f} {name}<={-((-V*10**6)//1)/10**6:.6f} reduction>={((1-V/L)*10**5//1)/10**5:.5f}',flush=True)
                assert V<L or (n==7 and fam=='ring' and name=='open cross')
