"""cache/*.npz -> out/metrics.npz-like per run files m/<tag>.npz : per step and hand the gap signals. 4 processes."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import sys; from pathlib import Path; from multiprocessing import Pool
import numpy as np
ME=Path(__file__).resolve().parent; (ME/'m').mkdir(exist_ok=True)
H={'L':(list(range(0,8)),slice(126,216)),'R':(list(range(9,17)),slice(36,126))}
BAND={'':(1,49),'_1_5':(1,5),'_6_20':(6,20),'_21_49':(21,49)}
def one(f):
    if '--all' not in sys.argv and (ME/'m'/f.name).is_file(): return
    d=np.load(f); P=d['P'].astype(np.float32); x=d['x']; cut=d['cut']; T=len(P); A=np.arange(50); q=np.arange(T)[:,None]-A
    ok=(q>=0)&(cut[np.maximum(q,0)]==cut[:,None]); B=P[np.maximum(q,0),A]                     # T,50,216
    o={'S':d['S'][:,:18],'cut':cut}
    rms=lambda y:np.sqrt((y**2).mean(-1))
    def band(v,k,lo,hi):
        w=ok[:,lo:hi+1]; n=w.sum(1); return np.where(n>0,(v[:,lo:hi+1]*w).sum(1)/np.maximum(n,1),np.nan)
    for h,(a,t) in H.items():
        G={'D':rms(B[...,a]-B[:,:1,a]),'Darm':rms(B[...,a[:7]]-B[:,:1,a[:7]]),'Dgrip':rms(B[...,a[7:]]-B[:,:1,a[7:]]),'E':rms(B[...,t]-x[:,None,t]),'Enew':rms(B[...,t]-B[:,:1,t])}
        for n,v in G.items():
            for b,(lo,hi) in BAND.items(): o[f'{n}{b}_{h}']=band(v,n,lo,hi)
        b0=x[:20,t].mean(0); o[f'touch_{h}']=rms(x[:,t]-b0)                                   # control: touch size, no prediction
        bs=x[:20,t].mean(0); o[f'E+_{h}']=band(rms(B[...,t]-bs)-rms(x[:,None,t]-bs),0,1,49); o[f'G+_{h}']=band(B[:,:1,a[7]]-B[...,a[7]],0,1,49)
        e0=(B[5:30,1:,t]-x[5:30,None,t]); w=ok[5:30,1:,None]; e0=(e0*w).sum((0,1))/w.sum((0,1)); o[f'Ebase_{h}']=band(rms(B[...,t]-x[:,None,t]-e0),0,1,49)
    a=H['L'][0]+H['R'][0]; o['Dall']=band(rms(B[...,a]-B[:,:1,a]),0,1,49); o['Eall']=band(rms(B[...,36:]-x[:,None,36:]),0,1,49)
    np.savez(ME/'m'/f.name,**o)
if __name__=='__main__':
    F=sorted((ME/'cache').glob('*.npz'))
    with Pool(4) as p: list(p.imap_unordered(one,F))
    print(len(F))
