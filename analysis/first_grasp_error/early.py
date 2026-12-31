"""後から: 接近の途中で計画の狙いがいつ分かれるか（閉じる前45/30/20/10ステップ）-> out/early.txt"""
import re; from pathlib import Path; src=(Path(__file__).with_name('analyse.py')).read_text().split("say('\\n== 0")[0]; exec(src); out.clear()
F2=pd.read_csv(ME/'out/first2.csv'); F['Lrel']=F2.Lrel; F['e_cuff']=F.hand-F.ideal
say('計画の狙い - 理想（mm）。閉じる l ステップ前に作られた計画')
for l in (45,30,20,10): F[f'a{l}']=F[f'aimx{l}']-F.ideal; D[f'a{l}']=D[f'aimx{l}']-D.ideal; say(f'  {l:2d}前: 空振り {b(F[F.miss][f"a{l}"])} | 把持 {b(F[F.ok][f"a{l}"])} | 位置の中の差 {diff(F,f"a{l}")} | 学習教示 {b(D[D.ok&(D.sp=="train")][f"a{l}"])} | 未学習 {b(D[D.ok&(D.sp!="train")][f"a{l}"])}')
F['amean']=F[['a45','a30','a20','a10']].mean(axis=1); say('  4時点の平均:',diff(F,'amean'),' 空振り',b(F[F.miss].amean),'把持',b(F[F.ok].amean))
c=lambda x,y:(lambda e:np.corrcoef(e[x]-e.groupby('pos')[x].transform('mean'),e[y]-e.groupby('pos')[y].transform('mean'))[0,1])(F.dropna(subset=[x,y]))
say('  位置の中の相関: 実際の手のずれと',' '.join(f'{l}前 {c(f"a{l}","e_cuff"):.2f}' for l in (45,30,20,10)),f'平均 {c("amean","e_cuff"):.2f} | 左手のずれと狙い平均 {c("Lrel","amean"):.2f}')
(ME/'out/early.txt').write_text('\n'.join(out)+'\n')
