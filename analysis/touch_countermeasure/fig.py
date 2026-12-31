import re,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
from pathlib import Path; TC=Path(__file__).resolve().parent
J=[f.name for f in fm.fontManager.ttflist if re.search('CJK JP|IPA|TakaoP|Noto Sans JP',f.name)]; plt.rcParams.update({'font.family':J[0],'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
D=pd.read_csv(TC/'out/score.csv').set_index('名前'); X={}
for l in (TC/'out/extra.txt').read_text().splitlines():
    m=re.match(r'(.+?): 右手（時点をそろえる） 実機 ([\d.]+)',l)
    if m: X[m[1]]=float(m[2])
g={'触覚の水増しが弱い／無い（学習済み）':('#2a78d6',{'④':'④','⑭意図目標':'⑭','③offset(OFF16K)':'③','CAM16K(augなし)':'CAM16K'}),'触覚の水増し（場所・強さ）あり':('#eb6834',{'場所augだけ':'場所だけ','強さaugだけ':'強さだけ','強さ場所aug+除去(⑤)':'場所+強さ','SS16K':'SS16K'}),'触覚を腕から外す・欠落させる':('#8a5cc2',{'⑬腕に触覚なし':'⑬','⑫b腕の重み':'⑫改','⑦触覚dropout.1':'欠落10%'}),'学習なしで④に粗い触覚を入れる':('#1a8f5a',{'A両手を強さだけ(腕のみ)':'腕だけ強さに\n（推奨案の下調べ）','G左を強さだけ':'左を強さだけ'})}
off={'④':(8,4),'腕だけ強さに\n（推奨案の下調べ）':(-8,-34),'左を強さだけ':(8,4)}
f,ax=plt.subplots(figsize=(9,5.6))
for l,(c,d) in g.items():
    ax.scatter([X[k] for k in d],[D.c_R_empty[k]*100 for k in d],s=70,color=c,label=l,zorder=3)
    for k,t in d.items(): ax.annotate(t,(X[k],D.c_R_empty[k]*100),xytext=off.get(t,(8,4)),textcoords='offset points',fontsize=10)
ax.set_xlabel('左の触覚の当たり方だけを替えたときの、右手の計画の動き（mm、小さいほど引かれない）'); ax.set_ylabel('右の空振り後に右手を開く計画を出す割合（%、大きいほど気づく）'); ax.set_xlim(-1,38); ax.set_ylim(0,110); ax.grid(color='#eee'); ax.legend(frameon=False,fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2); ax.set_title('左上ほど望ましい（右手の時点をそろえた値、空振り96試行）',fontsize=11); f.tight_layout(); f.savefig(TC/'fig_tradeoff.png',dpi=140)
