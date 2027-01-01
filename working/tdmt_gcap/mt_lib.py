import os,sys; HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0,ROOT)
import numpy as np
from scipy.signal import butter,sosfilt
from eps207.moment_tensor import *
from eps207.focal_mechanism import *
D=ROOT+'/examples/data/'
g=np.load(D+'geysers_green_gil7.npz'); e=np.load(D+'synthetic_true_earth.npz'); w=np.load(D+'geysers_mw5_waveforms.npz')
K=("TSS","TDS","RSS","RDS","RDD","ZSS","ZDS","ZDD","REX","ZEX")
g7={k:g[k][6].astype(float) for k in K}; az=w['azimuth'].astype(float); dist=w['distance_km'].astype(float)
iu=np.triu_indices(3)
def mat(m): M=np.zeros((3,3)); M[iu]=m; return M+M.T-np.diag(np.diag(M))
ang=lambda a,b:np.degrees(np.arccos(np.clip(np.sum(mat(a)*mat(b))/np.linalg.norm(mat(a))/np.linalg.norm(mat(b)),-1,1)))
dc=lambda mech: moment_tensor(*normal_and_slip(*np.transpose([mech])))[0][iu]
rand=lambda rng:(rng.uniform(0,360),np.degrees(np.arccos(rng.random())),rng.uniform(-180,180))
def bp(x,lo,hi): return sosfilt(butter(3,[lo,hi],'bandpass',fs=10,output='sos'),x)[...,::10]
G=tensor_green(g7,az)
