from edit import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['font.family']='Noto Sans CJK JP'
f=pd.read_csv(ME/'succ.csv'); Z=dict(np.load(ME/'succ.npz')); (ME/'runs_success').mkdir(exist_ok=True)
CX,CY=np.arange(10)*32+16.,np.arange(8)*30+15.
def dseg(o,x,y):
    a,b=o[:2],o[2:]; ab=b-a; u=np.clip(((x-a[0])*ab[0]+(y-a[1])*ab[1])/max(ab@ab,1e-6),0,1); return np.hypot(x-a[0]-u*ab[0],y-a[1]-u*ab[1])
print('strongest cell within 24 px of opening / own tip / any of opening+both tips; chance = share of cells')
s=(f.kind=='success')&f.off.isin([-20,-5])&f.xl.notna()
for m in ('m4','m13','guided'):
    for n in ('feat','arm','occ'):
        A=[];C=[]
        for i,r in f[s&(f.model==m)].iterrows():
            M=Z['feat'][i] if n=='feat' else Z['arm'][i].mean(0) if n=='arm' else Z['occ'+r.side][i]
            o=r[['xl','yl','xr','yr']].values.astype(float); w=r[['lx','ly']].values.astype(float),r[['rx','ry']].values.astype(float); w=w if r.side=='L' else w[::-1]
            D=np.array([[(dseg(o,x,y)<24,np.hypot(*(w[0]-[x,y]))<24,np.hypot(*(w[1]-[x,y]))<24) for x in CX] for y in CY]); D=np.dstack([D[...,0],D[...,1],D.any(-1)]); j=np.unravel_index(M.argmax(),M.shape); A.append(D[j]); C.append(D.mean((0,1)))
        A=pd.DataFrame(A,index=f.run[s&(f.model==m)]); print(m,n,len(A),'opening %.2f own %.2f any %.2f'%tuple(A.mean()),'chance %.2f %.2f %.2f'%tuple(np.mean(C,0)),'any by run [%.2f,%.2f]'%(A[2].groupby(level=0).mean().min(),A[2].groupby(level=0).mean().max()))
def panel(ax,i,M):
    r=f.loc[i]; im=cv2.cvtColor(rd(r.run,int(r.t)),cv2.COLOR_BGR2RGB); m=cv2.resize(M.astype(np.float32),(320,240),interpolation=cv2.INTER_CUBIC).clip(0); m=m/m.max(); ax.imshow(im); ax.imshow(np.dstack([plt.cm.jet(m)[...,:3],.6*m]))
    if pd.notna(r.xl): ax.plot([r.xl,r.xr],[r.yl,r.yr],color='lime',lw=4)
    ax.plot([r.lx,r.rx],[r.ly,r.ry],'o',ms=10,mfc='yellow',mec='black'); ax.set_xlim(0,320); ax.set_ylim(239,0); ax.axis('off')
def trio(i): return Z['feat'][i],Z['arm'][i].mean(0),Z['occ'+f.side[i]][i]
N=('エンコーダの反応','腕の計画の参照先','隠すと計画が動く所')
fig,ax=plt.subplots(2,3,figsize=(11,7.4))
for j,(m,l) in enumerate((('m4','④'),('m13','⑬'))):
    c=f[(f.kind=='success')&(f.model==m)&(f.pos==10)&(f.side=='L')&(f.off==-20)]; i=c.index[0]; print(f.run[i])
    for a,M,n in zip(ax[j],trio(i),N): panel(a,i,M); a.set_title(f'{l} {n}',fontsize=16)
fig.text(.5,.02,'着衣に成功した実験（10cm、左手が閉じる約2秒前）　赤いほど強い\n緑線＝靴下の開口　黄丸＝左右の爪先',ha='center',fontsize=14); fig.tight_layout(rect=(0,.09,1,1)); fig.savefig(ME/'summary_success.png',dpi=130); plt.close(fig)
for run,g in f[(f.kind=='success')&(f.model!='guided')&f.off.isin([-20,-5])].groupby('run'):
    fig,ax=plt.subplots(len(g),3,figsize=(10,2.8*len(g)),squeeze=False)
    for k,i in enumerate(g.index):
        for a,M,n in zip(ax[k],trio(i),N): panel(a,i,M); a.set_title(f"{'左手' if f.side[i]=='L' else '右手'} {f.off[i]:+.0f}ステップ {n}",fontsize=10)
    fig.tight_layout(); fig.savefig(ME/f'runs_success/{run}.jpg',dpi=70); plt.close(fig)
