"""Same filtered traces to Dreger's compiled C program and to invert()."""
import os,subprocess,re
from mt_lib import *
W=os.path.join(HERE,'tdmt_run'); os.makedirs(W,exist_ok=True)
def helm(name,tr,dt=1.):
    with open(f'{W}/{name}','w') as f:
        f.write(f'{len(tr):8d}\n(6e13.5)\n')
        for x in tr:
            f.write('      0.0000e+00      0.0000e+00      0  0  0.00\n'); f.write(f'{len(x):8d}  {dt:8.5f}  0.0000e+00\n')
            for i in range(0,len(x),6): f.write(''.join(f'{v:13.5e}' for v in x[i:i+6])+'\n')
def tdmt(data,fund,shift,iso=6):
    """data (N,3,T+shift) TRZ; shift samples (>=1, 0 makes TDMT search)"""
    n=data.shape[0]; T=fund['TSS'].shape[-1]
    with open(f'{W}/mt_inv.in','w') as f:
        f.write(f'{n} 7 0 {iso} 0\n')
        for i in range(n): helm(f's{i}',data[i]); f.write(f's{i} {dist[i]:.3f} {az[i]:.5f} {shift[i]} {T}\n')
        for i in range(n): helm(f'g{i}',[fund[k][i]*(1 if j<5 else -1) for j,k in enumerate(K)]); f.write(f'g{i} 0 {T}\n')
    if os.path.exists(f'{W}/mt_inv.out'): os.remove(f'{W}/mt_inv.out')
    p=subprocess.run(['../tdmt_build/tdmt'],cwd=W,capture_output=True,text=True)
    o=open(f'{W}/mt_inv.out').read(); m=np.array([float(re.search(f'{c}=([-\\d.e+]+)',o).group(1)) for c in ('Mxx','Mxy','Mxz','Myy','Myz','Mzz')])
    return m,float(re.search('VarRed=([-\\d.e+]+)',o).group(1)),o
if __name__=='__main__':
    lo,hi=.02,.05; F={k:bp(v,lo,hi) for k,v in g7.items()}; GG=tensor_green(F,az); rng=np.random.default_rng(1)
    worst=0
    for j in range(6):
        Gt=G if j<3 else tensor_green({k:e[k][j-3].astype(float) for k in K},az)
        m0=dc(rand(rng))*400. if j else np.array([300,0,0,300,0,300.])
        u=np.einsum('sckt,k->sct',Gt,m0); u+=rng.normal(size=u.shape)*.05*abs(u).max((1,2),keepdims=True); x=bp(u,lo,hi)
        m,vr=invert(x,GG); mt,vt,o=tdmt(np.concatenate([np.zeros((8,3,1)),x],-1),F,[1]*8)
        print('planted',m0.round(1)); print('  ours',m.round(2),'%.2f'%vr); print('  TDMT',mt.round(2),vt); worst=max(worst,abs(m-mt).max()/np.linalg.norm(m))
    print('largest relative difference',worst)
    print(o)
