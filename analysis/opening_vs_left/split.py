"""後から（依頼者の質問を受けて）: 教示の回帰を学習用／学習に未使用に分け、④の教示上の計画でも同じ係数を出す -> out/split.txt"""
from pathlib import Path
exec((Path(__file__).resolve().parent/'reg.py').read_text().split('for w in (0,1):')[0])
D['mid']=D[['aimx30','aimx20','aimx10']].mean(axis=1); K=D[D.ok]
say(f'全{len(D)}本 / 把持成功{len(K)}本'); say(str(pd.crosstab(K.sp,K.pos,margins=True))); say(str(pd.crosstab(D.sp,D.ok)))
say('実機1回目 '+str(F.groupby('pos').size().to_dict()))
for w in (1,0):
    for n,d in (('学習用',K[K.sp=='train']),('未使用(test+eval)',K[K.sp!='train'])):
        go(n+' 人の手',d,'hand',w); go(n+' ④の計画(30〜10前)',d,'mid',w); go(n+' ④の計画(10前)',d,'aimx10',w)
    go('実機1回目の手',F,'hand',w); go('実機1回目の計画(30〜10前)',F,'mid',w)
(O/'out/split.txt').write_text('\n'.join(out)+'\n')
