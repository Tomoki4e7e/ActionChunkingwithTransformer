import re,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
from pathlib import Path; LC=Path(__file__).resolve().parent
J=[f.name for f in fm.fontManager.ttflist if re.search('CJK JP|IPA|TakaoP|Noto Sans JP',f.name)]; plt.rcParams.update({'font.family':J[0],'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
W=pd.read_csv(LC/'out/grasp.csv',index_col=0)
for c in ('sL','D'): W[c]-=W.groupby(['dom','pos'])[c].transform('mean')
S=pd.read_csv(LC/'out/sim_実機.csv'); P=S.pivot(index='r',columns='c',values='D'); d=S.drop_duplicates('r').set_index('r'); P['pos']=W.pos; P['real']=d.Dreal; P['don']=d.donor.map(d.Dreal)
P=P.apply(lambda v:v-v.groupby(W.pos.reindex(v.index)).transform('mean') if v.name!='pos' else v)
fig,ax=plt.subplots(1,3,figsize=(14,4.8))
for x,k,c,t in ((ax[0],'実機','#eb6834','実機（④が左手を動かす、71試行）'),(ax[1],'学習用教示','#2a78d6','学習に使った教示（操縦者が動かす、97本）')):
    e=W[W.dom==k].dropna(subset=['sL','D']); x.scatter(e.sL,e.D,s=26,color=c,alpha=.75,edgecolor='white',lw=.5); b=np.polyfit(e.sL,e.D,1); q=np.array([e.sL.min(),e.sL.max()]); x.plot(q,np.polyval(b,q),color='#333',lw=1.5); x.set_title(f'{t}\n相関 {np.corrcoef(e.sL,e.D)[0,1]:+.2f}',fontsize=11); x.set_xlim(-45,45); x.set_ylim(-45,45)
    x.set_xlabel('つかんだ直後の触覚が左手の計画を動かす量（mm、+は膝側）',fontsize=10); x.set_ylabel('その後の左手の実際の移動（mm、+は膝側）',fontsize=10); x.axhline(0,color='#ccc',lw=.8,zorder=0); x.axvline(0,color='#ccc',lw=.8,zorder=0)
v=[('記録のまま','記録','real'),('つかんだ直後の\n値で固定','直後で固定','real'),('別の試行の値','別試行の直後','real'),('別の試行の値\n（借りた試行の移動と比較）','別試行の直後','don')]; r=[P[[a,b]].dropna().corr().iloc[0,1] for _,a,b in v]; y=np.arange(4)[::-1]; ax[2].barh(y,r,.55,color=['#eb6834']*3+['#8a5cc2']); [ax[2].text(max(a,0)+.02,b,f'{a:+.2f}',va='center') for a,b in zip(r,y)]; ax[2].set_yticks(y,[n for n,_,_ in v]); ax[2].set_xlim(-.1,1.1); ax[2].axvline(0,color='#888',lw=.8); ax[2].set_title('模擬: 左の触覚だけを替えて進めたときの\n左手の移動と、実際の移動との相関',fontsize=11)
fig.tight_layout(); fig.savefig(LC/'fig_order.png',dpi=140)
