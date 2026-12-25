"""Where do the (4) and (13) approaches separate? Executed left-hand x (px fit, relative to the sock edge) by step, and on identical early frames the planned
50-step advance of each model. -> out/approach.txt"""
from common import *
from scipy.stats import wilcoxon,mannwhitneyu as mw
G=pd.read_csv(OUT/'gap.csv');R=pd.read_csv(OUT/'runs.csv').set_index('run');fit=np.load(ROOT/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb/scene_shift_fit.npz')
px=lambda q:q@fit['J_left'].T+fit['b_left'];X={};S0=[]
for r in G.itertuples():
    S=load(ONLINE/f'eval_{r.run}')[[f'observed_{i}' for i in range(18)]].to_numpy();X[r.run]=px(S[:,:7])-[r.sock_x,r.sock_y];S0.append(np.rad2deg(S[0,:7]))
S0=np.array(S0);m=(G.model=='m13').to_numpy();print('start pose left arm (deg) mean m4',S0[~m].mean(0).round(2),'m13',S0[m].mean(0).round(2),'sd',S0.std(0).round(2))
for t in range(0,121,15):
    a=np.array([X[r][t,0] for r in G.run]);o=[f'{p:g}cm m4 {a[(~m)&(G.pos==p)].mean():.1f} m13 {a[m&(G.pos==p)].mean():.1f}' for p in(10,15)];print(f't{t:3d} executed x-edge',' | '.join(o),'p(10cm) %.3f'%mw(a[(~m)&(G.pos==10)],a[m&(G.pos==10)])[1])
C={(r,k):np.load(OUT/'replay'/f'{r}_{k}.npy') for r in G.run for k in('m4','m13')}
print('identical frames: planned x advance over the chunk (last step - now), px')
for a,b in((0,1),(1,20),(20,40),(40,60),(60,80),(80,100)):
    adv={k:np.array([np.median([px(C[r,k][t,-1,:7])[0]-(X[r][t,0]+G[G.run==r].sock_x.iloc[0]) for t in range(a,b)]) for r in G.run]) for k in('m4','m13')}
    mx={k:np.array([np.median([px(C[r,k][t,:,:7])[:,0].max()-G[G.run==r].sock_x.iloc[0] for t in range(a,b)]) for r in G.run]) for k in('m4','m13')};d=adv['m13']-adv['m4']
    print(f't{a}-{b}: advance m4 {adv["m4"].mean():.1f} m13 {adv["m13"].mean():.1f} diff {np.median(d):.1f} p={wilcoxon(d)[1]:.4f}  (on m4 frames {np.median(d[~m]):.1f}, on m13 frames {np.median(d[m]):.1f}) | furthest m4 {mx["m4"].mean():.1f} m13 {mx["m13"].mean():.1f}')
