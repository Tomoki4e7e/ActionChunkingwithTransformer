"""Robot response fitted on today's 40 runs: x[t+1]-x[t] = a (cmd[t]-x[t]) + b (x[t]-x[t-1]) + c, per arm joint; fit on half of the runs, checked by free simulation on the rest. -> out/dyn.npz"""
from common import *
A=[*range(7)]+[*range(9,16)]; deg=np.rad2deg; R=pd.read_csv(REAL/'runs.csv').run; D=[]
for r in R:
    d=pd.read_csv(ONLINE/f'eval_{r}/inference.csv'); nm=[c for c in d.columns if not c.startswith(('observed_','predicted_')) and '/' in c][:18]
    o,c=d[[f'observed_{i}' for i in range(18)]].to_numpy(float)[:,A],d[nm].to_numpy(float)[:,A]; D.append((o,c))
def fit(D):
    P=[]
    for j in range(14):
        X=np.concatenate([np.c_[(c[1:-1]-o[1:-1])[:,j],(o[1:-1]-o[:-2])[:,j],np.ones(len(o)-2)] for o,c in D]); Y=np.concatenate([(o[2:]-o[1:-1])[:,j] for o,c in D]); P.append(np.linalg.lstsq(X,Y,rcond=None)[0])
    return np.array(P)
p=fit(D[::2]); E=[];M=[]
for o,c in D[1::2]:
    x,v=o[1].copy(),o[1]-o[0]
    for t in range(1,len(o)-1):
        n=p[:,0]*(c[t]-x)+p[:,1]*v+p[:,2]; x,v=x+n,n
        if t%10==0: E.append(x-o[t+1]); M.append(c[t]-o[t+1])
print('a',p[:,0].round(2),'b',p[:,1].round(2),'steady offset deg',deg(p[:,2]/p[:,0]).round(2),'steady response a/(1-b)',(p[:,0]/(1-p[:,1])).round(2))
print('free simulation error, median abs deg',np.median(np.abs(deg(E)),0).round(2),' baseline: command itself',np.median(np.abs(deg(M)),0).round(2))
np.savez(OUT/'dyn.npz',p=fit(D))
