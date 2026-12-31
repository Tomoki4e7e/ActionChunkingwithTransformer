"""段階3: 感度の比較。同じ量だけ動かして教示と実機の④の反応を比べる -> out/gain.txt"""
from base import *
fit_=np.load(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb/scene_shift_fit.npz'); KL,KR=fit_['K_left'],fit_['K_right']; PXMM=2.68; out=[]; say=lambda s:(print(s),out.append(s)); rng=np.random.default_rng(0)
yy,xx=np.mgrid[0:240,0:320].astype(np.float32); sm=lambda v:np.clip(v,0,1)**2*(3-2*np.clip(v,0,1))
warp=lambda i,dy: cv2.remap(i,xx,(yy-dy).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
rows=[]
for r,x in T.iterrows():
    S_=[];I_=[];K=[]; yc=(x.oyl+x.oyr)/2; v=sm((yy-(yc-28))/12)*sm(((yc+45)-yy)/30); W=v*sm((x.oxr+10-xx)/8)*sm((xx-x.oxl+4)/8); Lw=sm((x.oxl-4-xx)/8); Rw=sm((xx-x.oxr-6)/8)
    for l in (10,20,30):
        t=x.close-l; a,ia=state(r)[t],image(r,t); K.append((l,'元',0.)); S_.append(a); I_.append(ia)
        for d in (-8,8):
            s=a.copy(); s[:7]=a[:7]+KL@np.array([0,d]); dl=pos(s[None,:7],'L')[0][0]-pos(a[None,:7],'L')[0][0]; z=a.copy(); z[RA]=a[RA]+KR@np.array([0,d]); dr=pos(z[None,RA])[0][0]-pos(a[None,RA])[0][0]
            for n,q,i,m in (('開口（画像）',a,warp(ia,d*W),-d*PXMM),('左手（画像+関節）',s,warp(ia,d*Lw),dl),('左腕の関節だけ',s,ia,dl),('左手側の画像だけ',a,warp(ia,d*Lw),dl),('右手（画像+関節）',z,warp(ia,d*Rw),dr),('右腕の関節だけ',z,ia,dr),('右手側の画像だけ',a,warp(ia,d*Rw),dr)): K.append((l,n,m)); S_.append(q); I_.append(i)
    P=plan(S_,I_); o={k[0]:p for k,p in zip(K,P) if k[1]=='元'}; rows+=[(r,x.dom,k[0],k[1],k[2],p-o[k[0]]) for k,p in zip(K,P) if k[1]!='元']
D=pd.DataFrame(rows,columns=['run','dom','l','n','m','d']); D.to_csv(MG/'out/gain.csv',index=False,float_format='%.5g')
def bt(e): q=e.assign(p=e.d*e.m,q=e.m**2).groupby('run')[['p','q']].sum().to_numpy(); i=rng.integers(0,len(q),(3000,len(q))); return q[:,0].sum()/q[:,1].sum(),q[i,0].sum(1)/q[i,1].sum(1)
f=lambda b,m:f'{b:+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}]'
say('右手の計画の移動 / 動かした量（mm/mm）、閉じる30・20・10前。n '+str(T.dom.value_counts().to_dict()))
for n,g in D.groupby('n',sort=False):
    B={k:bt(h) for k,h in g.groupby('dom')}; say(f'{n}: '+' | '.join(f'{k} {f(*B[k])}' for k in ('学習用教示','未使用教示','実機'))+' | 実機-学習用 '+f(B['実機'][0]-B['学習用教示'][0],B['実機'][1]-B['学習用教示'][1])+' 実機-未使用 '+f(B['実機'][0]-B['未使用教示'][0],B['実機'][1]-B['未使用教示'][1]))
    if '関節だけ' in n or '開口' in n: say('    時刻別 '+' '.join(f'{k}:'+'/'.join(f'{(q.d*q.m).sum()/(q.m**2).sum():+.2f}' for _,q in h.groupby('l')) for k,h in g.groupby('dom'))+'（10/20/30前）')
(MG/'out/gain.txt').write_text('\n'.join(out)+'\n')
