from edit import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['font.family']='Noto Sans CJK JP'
f=pd.read_csv(ME/'score.csv'); M=np.load(ME/'maps.npz'); T={'A':'空振りの直前','C':'開き直した直後','D':'次に閉じる直前'}
def panel(ax,i,k,mark=True):
    r=f.loc[i]; im=cv2.cvtColor(rd(r.run,int(r.t)),cv2.COLOR_BGR2RGB); m=cv2.resize(M[k][i].astype(np.float32),(320,240),interpolation=cv2.INTER_CUBIC).clip(0); m=m/m.max()
    ax.imshow(im); ax.imshow(plt.cm.jet(m)*np.array([1,1,1,0])+np.dstack([np.zeros((240,320,3)),.6*m]),interpolation='bilinear')
    if pd.notna(r.xl): ax.plot([r.xl,r.xr],[r.yl,r.yr],color='lime',lw=4)
    if mark: ax.plot(r.dec_px,r.dec_py,'x',color='white',ms=13,mew=4)
    ax.axis('off')
fig,ax=plt.subplots(2,3,figsize=(11,8.2))
for j,(run,side,n) in enumerate((('m4r2bin_normal_10cm_01','R','④ 10cm・右手'),('m13r2bin_normal_10cm_05','R','⑬ 10cm・右手'))):
    for c,p in enumerate('ACD'):
        i=f[(f.run==run)&(f.side==side)&(f.phase==p)].index[0]; panel(ax[j,c],i,'feat'); ax[j,c].set_title(f'{n}\n{T[p]}',fontsize=16)
fig.text(.5,.012,'色（赤いほど強い）＝画像エンコーダの反応　緑線＝靴下の開口　白×＝腕の計画が最も参照した場所',ha='center',fontsize=13)
fig.tight_layout(rect=(0,.045,1,1)); fig.savefig(ME/'summary.png',dpi=130); plt.close(fig)
(ME/'runs').mkdir(exist_ok=True)
for run,g in f[f.phase.isin(['A','C','D'])].groupby('run'):
    g=g.reset_index(); L=g[g.phase=='A'].reset_index(drop=True); fig,ax=plt.subplots(len(L),6,figsize=(20,3.2*len(L)+.8),squeeze=False)
    for a,i0 in enumerate(L['index']):
        for c,p in enumerate('ACD'):
            for b,k in enumerate(('feat','dec')): panel(ax[a,2*c+b],i0+c,k,b==1); ax[a,2*c+b].set_title(f"{'左手' if L.side[a]=='L' else '右手'} {T[p]} {f.t[i0+c]}\n{'エンコーダ' if b==0 else '腕の計画の参照先'}",fontsize=11)
    assert (f.run[L['index']+2]==run).all() and (f.phase[L['index']+2]=='D').all()
    fig.suptitle(run); fig.tight_layout(); fig.savefig(ME/f'runs/{run}.jpg',dpi=70); plt.close(fig)
