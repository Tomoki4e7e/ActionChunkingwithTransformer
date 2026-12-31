import re,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
from pathlib import Path; MG=Path(__file__).resolve().parent
J=[f.name for f in fm.fontManager.ttflist if re.search('CJK JP|IPA|TakaoP|Noto Sans JP',f.name)]; plt.rcParams.update({'font.family':J[0],'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
t=(MG/'out/decomp.txt').read_text().split('■ 45前')[0]; a,b=t.split('開口の高さに対する係数'); N=r'([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]'
fig,ax=plt.subplots(1,2,figsize=(12,5.6),sharey=True)
for x,s,ti in ((ax[0],a,'左手が1 cm高いとき'),(ax[1],b,'開口が1 cm高いとき')):
    R=[(m[0].replace('画像:','画像：'),np.array(m[1:],float)*10) for m in re.findall(r'  (\S+): 学習用 '+N+' 未使用 '+N+' 実機 '+N,s)]; y=np.arange(len(R))[::-1]
    for k,(c,l,o) in enumerate((('#2a78d6','学習に使った教示を入力（99本）',0),('#eb6834','実機の1回目（72試行）',6))):
        v=np.array([r[1][o:o+3] for r in R]); x.barh(y+.19-.38*k,v[:,0],.34,color=c,label=l); x.errorbar(v[:,0],y+.19-.38*k,xerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],fmt='none',ecolor='#333',lw=1)
    x.set_yticks(y,[r[0] for r in R]); x.axvline(0,color='#888',lw=.8); x.axhline(.5,color='#ccc',lw=.8); x.set_title(ti+'、右手の計画が何mm高いか'); x.set_xlabel('mm（線は95%区間）')
ax[0].legend(loc='lower right',bbox_to_anchor=(1,.12),frameon=False,fontsize=10); fig.tight_layout(); fig.savefig(MG/'fig_modality.png',dpi=150)
