"""Regenerates the hexagon witnesses (floating-point proposals, accepted only after the exact check). Designs are kept.   python3 make_witness.py"""
import certify as c,json,time
from core import *
from multiprocessing import Pool
CUT={(7,'cross'):.5385,(7,'ring'):.538,(19,'cross'):.272,(19,'ring'):.270}
def attempt(mod,fam,n,p,q,h,Y0):
    X=lattice(n);s=(p+h/2)/1e6;t=(q+h/2)/1e6
    X=X@np.array([[s,t],[-t,s]])
    i,j=np.triu_indices(n,1)
    # low-rank dual
    val,pr,Y=lower(mod,X,Y0=Y0,rank=5)
    if val<CUT[n,fam]:return None,val,Y
    W=Y@Y.transpose(0,2,1);d=X[i]-X[j];C=np.cos(2*np.pi*d@mod.U.T);I=(n+2*W[:,i,j]@C)*mod.g
    a=(I*mod.T).sum(1)/(I*I).sum(1);R=a[:,None]*I-mod.T;Tt=c.MASKS[fam];ix=c.base(n)[2]
    cor=[c.corner(n,u,v)/1e9 for u,v in((p,q),(p+h,q),(p,q+h),(p+h,q+h))]
    ones=[x.sum(1)[ix] for x in cor];gm=[(x@mod.g)[ix] for x in cor]
    ww=np.zeros((4,1089),dtype=np.int64);diag=[]
    for k in range(4):
        r=R[k]*mod.g;M=[(x@r)[ix] for x in cor]
        mc=np.mean(M,axis=0);L=np.einsum('ij,ij->i',mc@Y[k],Y[k])
        dm=[np.einsum('ij,ij->i',m@Y[k],Y[k]) for m in M];dm=[x-x.mean() for x in dm]
        def ok(t):
            w=np.rint((r+t*mod.g)*1e6);e=float(c.allowance(n,h,w.astype(np.int64)))
            return all(np.linalg.eigvalsh((x@(w/1e6))[ix]-np.diag(q))[0]*n>e+n*1e-6 for x,q in zip(cor,dm)),e
        lo,hi=0.,.4
        if not ok(hi)[0]:return None,val,Y
        for _ in range(18):
            t=(lo+hi)/2
            if ok(t)[0]:hi=t
            else:lo=t
        w=np.rint((r+hi*mod.g)*1e6).astype(np.int64);ww[k]=w;e=c.allowance(n,h,w);ds=[]
        for x in dm:ds.append([int(v) for v in np.ceil((x+float(e)/n+1e-9)*1e15)])
        diag.append(ds)
    b=c.offset(Tt,ww)
    if b<CUT[n,fam]:return None,float(b),Y
    try:b=c.cell(fam,n,p,q,h,ww.tolist(),diag)
    except AssertionError:return None,-1,Y
    return [ww.tolist(),diag],float(b),Y
def visit(q):
    n,fam,p,qq,h=q;mod=bench(16,fam);out={}
    def go(p,q,h,Y):
        if c.outside(n,p,q,h):return
        r,v,Y=attempt(mod,fam,n,p,q,h,None if h>40000 else Y)
        if r:out[f'{p},{q},{h}']=r;return
        assert h>2500,(n,fam,p,q,h,v)
        for x in(p,p+h//2):
            for y in(q,q+h//2):go(x,y,h//2,Y)
    go(p,qq,h,None);return out
if __name__=='__main__':
    for n in(7,19):
        for fam in('cross','ring'):
            t=time.time();J=[(n,fam,p,q,c.START) for p in range(0,c.PMAX[n]+c.START,c.START) for q in range(0,480000,c.START) if not c.outside(n,p,q,c.START)]
            J=[(n,fam,p+dx,q+dy,c.START//4) for _,_,p,q,_ in J for dx in range(0,c.START,c.START//4) for dy in range(0,c.START,c.START//4)]
            cells={}
            with Pool(2) as P:
                for o in P.imap_unordered(visit,J,chunksize=1):cells.update(o)
            name=f'witness_{fam}{n}.json';old=json.load(open(name));old['cells']=cells;json.dump(old,open(name,'w'),separators=(',',':'))
            print(n,fam,len(cells),round(time.time()-t),'s, sizes',sorted({int(k.split(",")[2]) for k in cells}),flush=True)
