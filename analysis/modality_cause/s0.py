"""段階0: 見かけでないか -> out/s0.txt"""
from pathlib import Path
exec(Path(__file__).with_name('tab.py').read_text())
F['mid']=F[['aimx30','aimx20','aimx10']].mean(axis=1); DD['mid']=DD[['aimx30','aimx20','aimx10']].mean(axis=1)
G={'学習用教示':DD[DD.sp=='train'],'未使用教示':DD[DD.sp!='train'],'実機':F}
def wi(d,cs): 
    d=d.dropna(subset=cs).copy()
    for c in cs: d[c]=d[c]-d.groupby('pos')[c].transform('mean')
    return d
for n,d in G.items():
    e=wi(d,['left','cuff','hand','mid']); k=np.sqrt(len(e)/(len(e)-5)); say(f'{n} n{len(e)}: 同じ位置の中のばらつきSD 左手 {e.left.std()*k:.1f} 開口 {e.cuff.std()*k:.1f} 右手 {e.hand.std()*k:.1f} 計画 {e.mid.std()*k:.1f} mm | 左手-開口の相関 {np.corrcoef(e.left,e.cuff)[0,1]:.2f}')
    say('   位置ごとの平均（左手-開口）: '+' '.join(f'{p:g}cm {v:+.0f}' for p,v in (d.left-d.cuff).groupby(d.pos).mean().items()))
    noise=((d.oyr-d.oyr0)*2.58).groupby(d.pos).apply(lambda v:v-v.mean()); say(f'   開口の開始時と閉じる直前の差のSD {noise.std():.1f} mm（上限の目安。実際の動きも含む）')
def co(d,y,nb=1000):
    e=d.dropna(subset=[y,'left','cuff']).reset_index(drop=True); pc=e.pos.astype('category').cat.codes.to_numpy(); A=e[['left','cuff',y]].to_numpy(float); npz=pc.max()+1
    def f(i):
        a=A[i]; p=pc[i]; n=np.bincount(p,minlength=npz).clip(1); a=a-np.stack([np.bincount(p,a[:,k],minlength=npz)/n for k in range(3)],1)[p]; return np.linalg.lstsq(a[:,:2],a[:,2],rcond=None)[0]
    b=f(np.arange(len(e))); m=np.array([f(rng.integers(0,len(e),len(e))) for _ in range(nb)]); return b,m
def sh(b,m): q=np.percentile(m,[2.5,97.5],axis=0); return f'左手 {b[0]:+.2f} [{q[0,0]:+.2f},{q[1,0]:+.2f}] 開口 {b[1]:+.2f} [{q[0,1]:+.2f},{q[1,1]:+.2f}]'
say('\n係数（計画と実際の閉じ位置を両方とも同じ定義で）'); M={}
for n,d in G.items():
    for y,l in (('mid','計画'),('hand','実際')): M[n,y]=co(d,y); say(f'{n} {l}: {sh(*M[n,y])}')
for y in ('mid','hand'): b=M['学習用教示',y][0]-M['実機',y][0]; say(f'教示(学習用)-実機 {y}: {sh(b,M["学習用教示",y][1]-M["実機",y][1])}')
say('\n開口の測定誤差を足したときの教示の係数（実機で0になるにはどれだけの誤差が要るか）'); d=G['学習用教示'].dropna(subset=['mid'])
for s in (0,2.6,5.2,7.7,13): bs=np.mean([co(d.assign(cuff=d.cuff+rng.normal(0,s,len(d))),'mid',2)[0] for _ in range(100)],0); say(f'  誤差SD {s:4.1f}mm: 左手 {bs[0]:+.2f} 開口 {bs[1]:+.2f}')
say('\n左手と開口のばらつきの範囲をそろえた部分集合（位置ごとの平均からのずれ）')
for lim in (15,10):
    for n,d in G.items():
        e=wi(d,['left','cuff']); k=(e.left.abs()<lim)&(e.cuff.abs()<lim); say(f'  両方±{lim}mm以内 {n} n{int(k.sum())}: {sh(*co(d.loc[k[k].index],"mid"))}')
say('\n1回目の成否別（実機）')
for n,d in (('把持',F[F.ok.astype(bool)]),('空振り',F[F.miss.astype(bool)])): say(f'  {n} n{len(d)}: {sh(*co(d,"mid"))}')
(MG/'out/s0.txt').write_text('\n'.join(out)+'\n')
