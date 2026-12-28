import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt,sys
from core import *
import certify as c,json
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
W={(n,f):json.load(open(f'witness_{f}{n}.json')) for f in('cross','ring') for n in(7,19)};out=sys.argv[1]
fig,ax=plt.subplots(4,5,figsize=(7.4,6.1),layout='constrained')
for r,((n,f),d) in enumerate(W.items()):
    z=d['designs']['free layout'];X=np.array(z['x'])/1e6;p=np.array(z['p'])/1e6;m=bench(16,f);I=abs(np.exp(1j*p)@np.exp(-2j*np.pi*X@m.U.T))**2*m.g
    b=ax[r,0]
    for x in X:b.add_patch(plt.Circle(x,.2045,color='#056B70'))
    b.set(xlim=(-2.45,2.45),ylim=(-2.45,2.45),aspect='equal',xticks=[-2,0,2],yticks=[-2,0,2]);b.set_ylabel(f'{f} family, N = {n}',fontsize=8)
    for k in range(4):
        a=ax[r,k+1];im=a.imshow((I[k]/I[k].max()).reshape(33,33),origin='lower',cmap='inferno',vmin=0,vmax=1);a.contour(m.T[k].reshape(33,33),levels=[.5],colors='cyan',linewidths=.8);a.set(xticks=[],yticks=[])
for a,t in zip(ax[0],['Emitters','Disk','Horizontal bar','Vertical bar','Cross or ring']):a.set_title(t,fontsize=9)
fig.colorbar(im,ax=ax[:,1:],shrink=.5,label='Intensity / peak')
fig.savefig(out+'/fields.pdf')
fig,ax=plt.subplots(2,2,figsize=(6.8,4.5),layout='constrained')
for a,((n,f),d) in zip(ax.T.ravel(),W.items()):
    lo=[];R=[]
    for k,(w,_) in d['cells'].items():
        p,q,h=map(int,k.split(','));v=float(c.offset(c.MASKS[f],np.array(w)));R.append(((p*p+q*q)**.5/1e6,((p+h)**2+(q+h)**2)**.5/1e6,v))
    for l,r,v in R:a.plot([l,r],[v,v],color='#006773',lw=1,alpha=.6)
    U=float(c.upper(f,n,d['designs']['free layout']));a.axhline(U,color='#BA4629',ls='--',lw=1.6)
    if f=='cross' and n==7:a.axhline(float(c.upper(f,n,d['designs']['open cross'])),color='#444444',ls=':',lw=1.6);a.text(1.66,.487,'free layout',color='#BA4629',ha='right',fontsize=8);a.text(.43,.507,'open cross',color='#444444',fontsize=8)
    a.set(title=f'{f} family, N = {n}',xlabel='Hexagon pitch',ylabel='Error',xlim=(.42,c.PMAX[n]/1e6));a.grid(axis='y',alpha=.2)
fig.savefig(out+'/bounds.pdf')
