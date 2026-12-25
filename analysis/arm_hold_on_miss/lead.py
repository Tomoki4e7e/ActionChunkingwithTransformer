"""How far ahead of the OBSERVED joints is the command: newest plan's first action vs k=.01 ensemble, on the recorded ④/⑬ runs (10/15 cm, up to the first left close + 30);
and how the robot follows a command (fit on the published commands). Written after the owner's question on one-step execution."""
from common import *
A=[*range(7)]+[*range(9,16)]; deg=np.rad2deg
R=pd.read_csv(REAL/'runs.csv').set_index('run'); N={}
for r in R.index:
    d=pd.read_csv(ONLINE/f'eval_{r}/inference.csv'); names=[c for c in d.columns if not c.startswith(('observed_','predicted_')) and '/' in c][:18]
    N[r]=(d[[f'observed_{i}' for i in range(18)]].to_numpy(float),d[names].to_numpy(float))
X=[];Y=[]
for r,(o,c) in N.items(): X.append((c[:-1]-o[:-1])[:,A]); Y.append((o[1:]-o[:-1])[:,A])
X=np.concatenate(X);Y=np.concatenate(Y); ok=np.isfinite(X).all(1); X,Y=X[ok],Y[ok]
a=[(np.polyfit(X[:,j],Y[:,j],1)) for j in range(14)]
print('robot: next motion = gain*(command-observed)+bias; gain per joint',np.round([p[0] for p in a],2),'bias deg',np.round([deg(p[1]) for p in a],2))
print('command - observed, abs median/95% per joint (deg)',deg(np.percentile(abs(X),[50,95],axis=0)).round(2).tolist())
S=np.load(DATA/'train/robot_states.npy',mmap_mode='r');n=np.diff(np.load(DATA/'train/episode_end.npy'),prepend=0)
rms=lambda v:deg(np.sqrt((v**2).mean(-1)))
for m in ('m4','m13'):
    L={k:[] for k in ('c0','c1','c2','c4','c9','ens','cos','along0','alonge','prog')}
    for r in R.index:
        f=REAL/'replay'/f'{r}_{m}.npy'
        if not f.is_file(): continue
        P=np.load(f).astype(float); o=N[r][0]; T=min(len(P),len(o)-1)
        for t in range(50,T):
            q=np.arange(t-49,t+1);w=np.exp(-.01*np.arange(50));e=w@np.array([P[i][t-i][:7] for i in q])/w.sum(); x=o[t,:7]     # left arm (moves first)
            u=P[t][19,:7]-x; nu=np.linalg.norm(u)
            if rms(u)<2: continue                                # frames where the plan wants to move
            u/=nu
            for k in (0,1,2,4,9): L[f'c{k}'].append(deg((P[t][k,:7]-x)@u))
            L['ens'].append(deg((e-x)@u)); 
    print(m,'left arm, lead over the observed joints along the planned direction (deg, 7-joint norm), n',len(L['c0']),{k:np.percentile(v,[25,50,75]).round(2).tolist() for k,v in L.items() if v},'share c0<=0',round(np.mean(np.array(L['c0'])<=0),2),'ens<=0',round(np.mean(np.array(L['ens'])<=0),2))
