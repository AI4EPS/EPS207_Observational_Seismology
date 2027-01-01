"""The same filtered traces to gCAP's compiled C program (one window, whole record) and to invert()."""
import os,subprocess,re
from mt_lib import *
from scipy.signal import sosfiltfilt
W=os.path.join(HERE,'gcap_run'); os.makedirs(W+'/ev',exist_ok=True); os.makedirs(W+'/g7',exist_ok=True)
def zp(x): return sosfiltfilt(butter(3,[.02,.1],'bandpass',fs=10,output='sos'),np.concatenate([np.zeros(x.shape[:-1]+(300,)),x],-1))[...,300::10][...,:180]
def sac(name,x,i,**h):
    f=np.full(70,-12345.,'f4'); n=np.full(40,-12345,'i4'); f[[0,5,6,7]]=1,0,len(x)-1,0; f[50]=dist[i]; f[51]=az[i]
    for k,v in h.items(): f[{'t1':11,'t2':12,'t3':13,'t4':14,'user1':41,'user2':42}[k]]=v
    n[[6,9,15,35]]=6,len(x),1,1
    with open(f'{W}/{name}','wb') as o: o.write(f.tobytes()+n.tobytes()+b'-12345  '*24+x.astype('f4').tobytes())
# gCAP's sums (mt_radiat) equal ours when TDS, RSS, ZSS, REX, ZEX change sign
code={'TSS':('8',1),'TDS':('5',-1),'REX':('b',-1),'RSS':('7',-1),'RDS':('4',1),'RDD':('1',1),'ZEX':('a',-1),'ZSS':('6',-1),'ZDS':('3',1),'ZDD':('0',1)}
F={k:zp(v) for k,v in g7.items()}; T=100
for i in range(8):
    for k,(c,s) in code.items(): sac(f'g7/{i}.grn.{c}',s*F[k][i],i,t1=dist[i]/6.2,t2=dist[i]/3.5,user1=90,user2=90)
def gcap(x,max_shift,mw=5.0):
    for i in range(8):
        for c,d in zip('trz',x[i]): sac(f'ev/s{i}.{c}',d,i,t3=0,t4=T)
    s=f'35 {T} 0 {max_shift} 0 0 0.01 0.5\n0 0\n0 0 0\n0 0 1 0.01\n0\n0 0\n./g\n1 1 1\n-1 -1 -1 -1\n{mw} 0.1\n0 0.1\n0 0.1\n0 360 10\n0 90 10\n-180 180 10\n8\n'+''.join(f's{i} {i} 0 0 1 1 1 0 0\n' for i in range(8))
    out=f'{W}/ev/7.out'
    if os.path.exists(out): os.remove(out)
    p=subprocess.run(['../gcap_build/cap','ev','7'],cwd=W,input=s,capture_output=True,text=True,timeout=60)
    if not os.path.exists(out): raise SystemExit(f'cap failed {p.returncode} {p.stderr[-600:]}')
    o=open(out).read(); v=[float(a) for a in re.search('MomentTensor = (.*)',o).group(1).split()]
    return np.array(v[1:])*v[0]/1e13,float(re.search('reduction *([-\\d.]+)',o).group(1)),o
if __name__=='__main__':
    GG=tensor_green(F,az)[...,:T]; rng=np.random.default_rng(2); n=lambda a:np.linalg.norm(mat(a))
    for name,js in (('right',[None]*15),('wrong',[0,1,2]*5)):
        rows=[]
        for j in js:
            Gt=G if j is None else tensor_green({k:e[k][j].astype(float) for k in K},az)
            m0=dc(rand(rng))*3548.; u=np.einsum('sckt,k->sct',Gt,m0); u+=rng.normal(size=u.shape)*.05*abs(u).max((1,2),keepdims=True); x=zp(u)
            m,vr=invert(x[...,:T],GG); a,va,_=gcap(x,1); b,vb,_=gcap(x,8)
            rows.append((ang(m,m0),ang(a,m0),ang(b,m0),ang(a,m),n(a)/n(m),vr,va,vb,ang(b,m)))
        r=np.array(rows); print(name,'median: ours %.1f, gCAP1 %.1f, gCAP8 %.1f to truth; gCAP1-ours %.1f; M0 ratio %.2f; VR %.0f %.0f %.0f; gCAP8-ours %.1f'%tuple(np.median(r,0)),'gCAP8 better in',(r[:,2]<r[:,0]).sum(),'of',len(r),'max gCAP1-ours %.1f'%r[:,3].max(),'ratio range',r[:,4].min().round(2),r[:,4].max().round(2),flush=True)
