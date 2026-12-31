"""2 反映: 左手側を固定して履き口を動かす / 履き口を固定して左手側を動かす -> out/move.txt, out/move_check.jpg"""
from common2 import *
fit_=np.load(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb/scene_shift_fit.npz'); KL=fit_['K_left']; print('K_left',KL.shape); out=[]; say=lambda *a:(print(*a),out.append(' '.join(map(str,a)))); PXMM=2.68
yy,xx=np.mgrid[0:240,0:320].astype(np.float32); sm=lambda v:np.clip(v,0,1)**2*(3-2*np.clip(v,0,1))
def warp(i,dy): return cv2.remap(i,xx,(yy-dy).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def win(xl,xr,yc,mode):          # 変位の重み 0-1。左の境界(xl)の左は必ず0
    v=sm((yy-(yc-28))/12)*sm(((yc+45)-yy)/30); r=sm((xr+10-xx)/8)
    return v*r*(sm((xx-xl)/(xr-xl)) if mode=='右端だけ' else sm((xx-xl+4)/8))
SC=[s for s in scenes((6,15,30),3) if op(s[1],s[4]) is not None]; K=[];S=[];I=[]; chk=[]
for k,r,c,l,t in SC:
    a,ia=st(r)[0][t],im(r,t); o=op(r,t); yc=(o[1]+o[3])/2; K.append((k,r,c,l,'元',0.)); S.append(a); I.append(ia)
    for d in (-8,8):
        V=[('履き口の右端だけ',warp(ia,d*win(o[0],o[2],yc,'右端だけ')),a,d*-PXMM),('履き口全体',warp(ia,d*win(o[0],o[2],yc,'全体')),a,d*-PXMM),('対照: 同じ変形を床に',warp(ia,d*np.roll(win(o[0],o[2],yc,'全体'),(110,70),(0,1))),a,d*-PXMM)]
        s=a.copy(); s[:7]=a[:7]+KL@np.array([0,d]); dz=pos(s[None,:7],'L')[0][0]-pos(a[None,:7],'L')[0][0]; w=sm((o[0]-4-xx)/8); L=warp(ia,d*w); V+=[('左手（画像+関節）',L,s,dz),('左手（関節だけ）',ia,s,dz),('左手（画像だけ）',L,a,dz)]
        for n,i,q,m in V: K.append((k,r,c,l,n,m)); S.append(q); I.append(i)
        if d==8 and l==15 and k=='1回目' and len(chk)<4: chk.append(np.hstack([cv2.resize(v[0:120,60:250],None,fx=2,fy=2) for v in (ia,V[0][1],V[1][1],V[3][1])]))
cv2.imwrite(str(OV/'out/move_check.jpg'),cv2.cvtColor(np.vstack(chk),cv2.COLOR_RGB2BGR)); print(len(S),flush=True); P,_,_=run_(S,I)
D=pd.DataFrame(K,columns=['kind','run','c','l','n','m']); D['x']=P; D=D.join(D[D.n=='元'].set_index(['run','c','l']).x.rename('x0'),on=['run','c','l']); D['d']=D.x-D.x0; D=D[D.n!='元']; D['miss']=D.run.map(F.miss).astype(bool); D.to_csv(OV/'out/move.csv',index=False,float_format='%.5g')
def sl(e):
    q=e.assign(p=e.d*e.m,q=e.m**2).groupby('run')[['p','q']].sum().to_numpy(); i=rng.integers(0,len(q),(2000,len(q))); m=q[i,0].sum(1)/q[i,1].sum(1); return f'{q[:,0].sum()/q[:,1].sum():+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}] n{len(q)}'
for l,g in (('1回目 全部',D[D.kind=='1回目']),('1回目 空振り',D[(D.kind=='1回目')&D.miss]),('1回目 把持',D[(D.kind=='1回目')&~D.miss]),('空振り後',D[D.kind=='空振り後'])):
    say(l+'（右手の計画の移動 mm / 動かした量 mm）')
    for n,e in g.groupby('n',sort=False): say(f'  {n}: {sl(e)} | '+' '.join(f'{k}前 {(h.d*h.m).sum()/(h.m**2).sum():+.2f}' for k,h in e.groupby('l')))
(OV/'out/move.txt').write_text('\n'.join(out)+'\n')
