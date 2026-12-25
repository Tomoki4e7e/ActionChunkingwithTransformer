from common import *
R=pd.read_csv(OUT/'runs.csv').fillna('');Q=pd.read_csv(OUT/'reopen.csv');J={'firm':'しっかり','shallow':'浅い','miss':'空振り','none':'閉じず','yes':'完了','part':'途中まで','no':'不可'}
S=pd.read_csv(OUT/'settings.csv').set_index('run');o=['| 開始(JST) | run | 5/10/15cm | 重み | step | 左1回目 | 右1回目 | 空振り後に開くまで（1回目, step） | 着衣 | メモ |','|---|---|---|---|---:|---|---|---|---|---|']
for r in R.itertuples():
    q=Q[(Q.run==r.run)&(Q.n==1)&((Q.side=='L')&(r.L1=='miss')|(Q.side=='R')&(r.R1=='miss'))];d=', '.join(f"{'左' if x.side=='L' else '右'}{x.delay:.0f}" if x.opened else ('左' if x.side=='L' else '右')+'開かず' for x in q.itertuples()) or '–'
    h,m_,s=S.start[r.run].split(':');o.append(f"| {int(h)+9}:{m_} | {r.run} | {r.pos:g} | {'1' if r.cfg=='r2' else 'なし'} | {r.steps} | {J[r.L1]} | {J[r.R1]} | {d} | {J[r.dressed]}{'（不確か）' if r.uncertain else ''} | {r.note} |")
head='''# ④・⑬ 実機試験の解析（2026-12-23）

読み取りのみ。元のログは変えていない。`labels.py` = 画像からの判定、`out/runs.csv`・`out/closes.csv`・`out/reopen.csv` = 1 件ずつの値、`out/metrics.txt`・`out/extra.txt` = 集計、`out/sheets/` = run ごとの連続写真、`out/zoom/` = 拡大。
実行順：settings.py → closes.py → sheets.py → metrics.py → reopen.py → extra.py（labels.py は手で書いた判定）。

- 判定は番号を混ぜた連続写真で最初に付け、分かりにくいものは run 名の出る拡大画像と触覚で確かめた。拡大と触覚の表は先にモデル名つきで見ているので、完全な伏せ方ではない。
- 「着衣 完了」= 両手ではき口が画面の上端より上まで引き上げられ、手が離れた。かかとの位置やしわは確かめられない。
- 実施順は ④重み1 → ④なし → ⑬なし → ⑬重み1 のまとまりで、モデルの差と時間の影響は分けられない。
- 右腕の到達は右を最初に閉じた姿勢を、訓練デモの 5cm→15cm の軸に投影した値。オフラインの「追従の比」（計画）とは別の量。

## run の表

'''
(OUT.parent/'README.md').write_text(head+'\n'.join(o)+'\n')
(OUT.parent/'README.md').open('a').write('''
## ⑬ の左の最初の空振り（7/23、10・15cm のみでは 7/16）の原因調べ

使用者の確認：⑬ の試験中、靴下の置き方や左手側で変えたことはない。
gap.py（画像の位置）→ replay.py（CPU で同じ記録を両モデルに入れる。開ループ）→ replay_an.py → approach.py。値は out/gap.csv、out/replay.csv、out/replay.txt、out/approach.txt、確認図は out/zoom/gap_check.jpg。

- 靴下の最初の位置に、モデル差・空振りとの関係・試行順のずれは見られない（10〜15cm、小標本）。
- 閉じ始めの左手は ⑬ のほうが靴下の縁から約 5 px 手前（中央値 −64.5 対 −59.5、p=0.008）。空振り・浅い把持は −68、しっかりは −60.5（p=0.009）。ただし ⑬ の中だけでは、空振りと成功の差は確かでない。
- 閉じる前の 10 ステップの前進は ⑬ 2.5 px、④ 8 px。動いている途中で閉じたのではなく、手前で止まってから閉じている。指令と実測の差は両モデルとも約 1 px。
- 再計算は記録された指令と一致（差 0.0 度）。同じ画像と姿勢を入れると、近づき始め（〜60 ステップ）は ⑬ のほうが前進の計画が 2〜4 px 小さい。閉じる直前では両モデルの計画した位置に差がない。
- 1 台のカメラなので奥行きと高さは分からない。順運動学は検証されていないため使っていない（画像への線形の当てはめだけ使用）。
''')
