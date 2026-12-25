from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
f='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'; f=f if os.path.isfile(f) else '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'; fm.fontManager.addfont(f); plt.rcParams.update({'font.family':fm.FontProperties(fname=f).get_name(),'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
r='eval_m4r2bin_m4r2_trial_10cm_04'; i=runs()[r]; z=np.load(ME/f'out/{r}.npz'); C,W,S=z['C'],z['W'],z['S']; m=pos(S[:,RA])[:,0]; X=pos(C[...,RA])[...,0]; cmd=pos(z['cmd'])[:,0]; t0=i['t0']; a,b=t0-25,t0+240; t=np.arange(a,b); m0=m[t0]
old=np.array([np.mean([X[k-g,g] for g in range(30,50)]) for k in t])-m0; new=np.array([np.mean([X[k-g,g] for g in range(0,5)]) for k in t])-m0
fig,ax=plt.subplots(2,1,figsize=(11,7),sharex=True,height_ratios=[1,1.1])
for x in ax:
    for n,(p,q,_) in enumerate(i['closes']):
        if p<b: x.axvspan((p-t0)*.102,(min(q,b)-t0)*.102,color='#d9d9d9',lw=0,label='グリッパーが空のまま閉じている間' if n==0 else None)
    x.axhline(0,color='#888',lw=.8); x.set_ylabel('脚の上向きの位置(mm)\n0 = 最初の空振り')
s=(t-t0)*.102
ax[0].plot(s,m[t]-m0,color='#1f2937',lw=2.2,label='右手の実際の位置'); ax[0].plot(s,cmd[t]-m0,color='#2563eb',lw=1.4,label='送った指令(計画の平均)')
ax[1].plot(s,old,color='#c2410c',lw=2,label='古い計画の行き先(3〜5秒前に作成)'); ax[1].plot(s,new,color='#0f766e',lw=2,label='最新の計画の行き先(0〜0.5秒前に作成)'); ax[1].plot(s,cmd[t]-m0,color='#2563eb',lw=1.4,label='送った指令(計画の平均)')
ax[0].set_title('閉じている間に上がり、開いている間に少し戻る(10cm 4回目・つかみ直せなかった試行)',loc='left'); ax[1].set_title('閉じている間、古い計画は上へ引き、最新の計画は手前を目指す',loc='left'); ax[1].set_xlabel('最初の空振りからの時間(秒)')
for x in ax: x.legend(loc='upper left',bbox_to_anchor=(1.005,1),frameon=False,fontsize=9)
fig.tight_layout(); fig.savefig(ME/'example_10cm_04.png',dpi=130)
