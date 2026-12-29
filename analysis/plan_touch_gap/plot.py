from pathlib import Path; import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
ME=Path(__file__).resolve().parent; ja=[f.name for f in fm.fontManager.ttflist if 'CJK JP' in f.name or 'IPA' in f.name or 'Takao' in f.name]; plt.rcParams.update({'font.family':ja[0] if ja else 'sans-serif','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False}); print(ja[:1])
c=pd.read_csv(ME/'out/closes.csv'); c=c[(c.grp=='trial')&(c.n==1)&(c.h=='R')&c.miss.notna()]; M={t:np.load(ME/f'm/{t}.npz') for t in c.tag}
fig,ax=plt.subplots(1,2,figsize=(11,4.3)); K=np.arange(-20,21)
for a,s,t in ((ax[0],'E+','触覚の不足（予測した接触 − 実測）'),(ax[1],'G+','開く向きのずれ（最新の予測の幅 − 過去の予測の幅）')):
    for m,col,l in ((1,'#c8501e','空振り'),(0,'#2a6fb0','把持成功')):
        g=c[c.miss==m]; X=np.array([[M[r.tag][f'{s}_R'][r.close+k] if r.close+k<r.end else np.nan for k in K] for r in g.itertuples()]); n=np.isfinite(X).sum(0); X[:,n<5]=np.nan
        with np.errstate(all='ignore'): q=np.nanpercentile(X,[25,50,75],axis=0)
        a.plot(K,q[1],color=col,lw=2,label=f'{l}（{len(g)}回）'); a.fill_between(K,q[0],q[2],color=col,alpha=.18,lw=0)
    a.axvline(0,color='#888',lw=1,ls='--'); a.axhline(0,color='#ccc',lw=.8); a.set_title(t,fontsize=12); a.set_xlabel('右手が閉じてからのステップ（1ステップ約0.1秒）'); a.set_ylabel('標準化した値')
ax[0].legend(frameon=False,loc='lower left'); fig.tight_layout(); fig.savefig(ME/'out/gap_signals_right.png',dpi=200)
