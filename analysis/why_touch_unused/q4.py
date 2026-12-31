"""問い4 -> out/q4.txt"""
from base import *; import modality_split_act as MS; from scipy.stats import spearmanr
M=pd.read_csv(WY/'out/meta.csv',keep_default_na=False); r=M.index[M.k=='c'].to_numpy(); G=M.loc[r]; S,C=(np.load(WY/f'out/cache_{k}.npy')[r] for k in 'SC'); I=np.load(WY/'out/cache_I.npy',mmap_mode='r'); ix=G.i.to_numpy(); out=[]; say=lambda s:(print(s,flush=True),out.append(s))
w=np.where(G.dom=='R',16,7); K=np.arange(len(G)); P={}
def rate(p,h,q):
    k=((G.dom==h)&(G.d==q)).to_numpy(); o=(p[K,:20,w]>.035).any(1)[k].astype(float); g=pd.DataFrame({'o':o,'r':G.run[k].to_numpy()}).groupby('r').o.max().to_numpy(); i=np.random.default_rng(0).integers(0,len(g),(2000,len(g))); v=g[i].mean(1); return f'{100*g.mean():.0f} [{100*np.percentile(v,2.5):.0f},{100*np.percentile(v,97.5):.0f}]'
def show(n,p): P[n]=p; mv=np.linalg.norm(pos(p[:,19,RA])-pos(p[:,0,RA]),axis=1); k=lambda q:((G.dom=='R')&(G.d==q)).to_numpy(); say(f"{n}: 空振りで開く 左 {rate(p,'L','empty')} 右 {rate(p,'R','empty')} | 把持で誤開放 左 {rate(p,'L','grasp')} 右 {rate(p,'R','grasp')} | c2 {mv[k('empty')].mean()/mv[k('grasp')].mean():.2f}")
for n in CK:
    for f in ('policy_epoch_16000_seed_0.ckpt','policy_best.ckpt'):
        m=Mod(n,f); show(n+(' 16000' if '16000' in f else ' 最良'),m(S,I,C,ix)); 
        if n=='④' and '16000' in f: MS.install(m.m.model); show('④の重み+推論時だけ⑬の遮断',m(S,I,C,ix))
        del m; torch.cuda.empty_cache()
say('(4c) 右の空振りの入力: 開く計画の有無と腕、開いた後に同じ計画で再び閉じる割合')
k=((G.dom=='R')&(G.d=='empty')).to_numpy()
for n in ('④ 16000','⑬ 16000','①pc4 16000','②s1 16000'):
    p=P[n][k]; g=p[:,:,16]; o=(g[:,:20]>.035).any(1); mv=np.linalg.norm(pos(p[:,19,RA])-pos(p[:,0,RA]),axis=1); f=(g>.035).argmax(1); re=np.array([(a[j:]<.025).any() for a,j in zip(g,f)]); from sklearn.metrics import roc_auc_score
    say(f'  {n}: 開く {o.sum()}/{len(o)} 腕の移動 開く {mv[o].mean():.0f} / 開かない {mv[~o].mean():.0f} mm（区別のAUC {roc_auc_score(~o,mv):.2f}） 再び閉じる {100*re[o].mean():.0f}% 開き始め 中央値{np.median(f[o]):.0f}ステップ後 計画の最後の幅 {np.median(g[o,-1])*1000:.0f} mm')
D=pd.read_csv(R/'analysis/touch_countermeasure/out/score.csv'); D=D[~D['名前'].str.match(r'^[AG](両手|左)')]; say('(4d) 保存済みモデル '+str(len(D)))
for x,y in (('a_実機_L','c_L_empty'),('a_実機_R','c_R_empty'),('a_実機_L','c_R_empty')):
    for l,E in (('全部',D),('⑬⑫b以外',D[~D['名前'].str.contains('⑬|⑫b')])): rr=spearmanr(E[x],E[y]); say(f'  {x} と {y}（{l}{len(E)}）: 順位相関 {rr[0]:+.2f} (p={rr[1]:.3f})')
say(D[['名前','a_実機_L','a_実機_R','c_L_empty','c_R_empty','c2']].round(2).to_string(index=False))
(WY/'out/q4.txt').write_text('\n'.join(out)+'\n')
