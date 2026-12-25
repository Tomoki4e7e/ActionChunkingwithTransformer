# ④・⑬ 実機試験の解析（2026-12-23）

読み取りのみ。元のログは変えていない。`labels.py` = 画像からの判定、`out/runs.csv`・`out/closes.csv`・`out/reopen.csv` = 1 件ずつの値、`out/metrics.txt`・`out/extra.txt` = 集計、`out/sheets/` = run ごとの連続写真、`out/zoom/` = 拡大。
実行順：settings.py → closes.py → sheets.py → metrics.py → reopen.py → extra.py（labels.py は手で書いた判定）。

- 判定は番号を混ぜた連続写真で最初に付け、分かりにくいものは run 名の出る拡大画像と触覚で確かめた。拡大と触覚の表は先にモデル名つきで見ているので、完全な伏せ方ではない。
- 「着衣 完了」= 両手ではき口が画面の上端より上まで引き上げられ、手が離れた。かかとの位置やしわは確かめられない。
- 実施順は ④重み1 → ④なし → ⑬なし → ⑬重み1 のまとまりで、モデルの差と時間の影響は分けられない。
- 右腕の到達は右を最初に閉じた姿勢を、訓練デモの 5cm→15cm の軸に投影した値。オフラインの「追従の比」（計画）とは別の量。

## run の表

| 開始(JST) | run | 5/10/15cm | 重み | step | 左1回目 | 右1回目 | 空振り後に開くまで（1回目, step） | 着衣 | メモ |
|---|---|---|---|---:|---|---|---|---|---|
| 13:01 | m4r2bin_normal_5cm_01 | 5 | 1 | 518 | しっかり | 空振り | 右13 | 不可 | right closes 9x empty in place, left keeps holding |
| 13:04 | m4r2bin_normal_5cm_02 | 5 | 1 | 390 | しっかり | 浅い | – | 不可 | right pulls to ~t230, slips (heel), opens at t245, then 2 empty closes in place |
| 13:06 | m4r2bin_normal_10cm_01 | 10 | 1 | 543 | しっかり | 空振り | 右10 | 不可 | right closes 12x empty in place, left keeps holding |
| 13:08 | m4r2bin_normal_10cm_02 | 10 | 1 | 578 | しっかり | しっかり | – | 完了 |  |
| 13:11 | m4r2bin_normal_5cm_03 | 5 | 1 | 529 | しっかり | しっかり | – | 完了 |  |
| 13:13 | m4r2bin_normal_5cm_04 | 5 | 1 | 1200 | しっかり | しっかり | – | 完了 | dressed at t260, then more motions until step 1200 |
| 13:17 | m4r2bin_normal_15cm_01 | 15 | 1 | 420 | しっかり | しっかり | – | 完了 |  |
| 13:26 | m4bin_normal_10cm_01 | 10 | なし | 695 | しっかり | しっかり | – | 完了 |  |
| 13:39 | m4bin_normal_10cm_02 | 10 | なし | 461 | しっかり | 空振り | 右開かず | 不可 | right stays closed empty, arms stand still |
| 13:41 | m4bin_normal_10cm_03 | 10 | なし | 550 | しっかり | 空振り | 右開かず | 不可（不確か） | right stands at the edge without pulling; label from touch pattern (cos .94) and no motion of the edge |
| 13:44 | m4bin_normal_10cm_04 | 10 | なし | 274 | しっかり | 閉じず | – | 不可 | right waits open at the edge, never closes, stopped at step 274 |
| 13:48 | m4bin_normal_10cm_05 | 10 | なし | 478 | しっかり | 空振り | 右開かず | 不可 | right stays closed empty |
| 13:50 | m4bin_normal_5cm_01 | 5 | なし | 341 | しっかり | しっかり | – | 完了 |  |
| 13:52 | m4bin_normal_5cm_02 | 5 | なし | 562 | 浅い | 閉じず | – | 不可 | left drags the sock off the foot; right closes only at t445, empty |
| 13:55 | m4bin_normal_5cm_03 | 5 | なし | 385 | しっかり | しっかり | – | 完了 |  |
| 13:57 | m4bin_normal_15cm_01 | 15 | なし | 490 | しっかり | しっかり | – | 完了 |  |
| 14:00 | m4bin_normal_15cm_02 | 15 | なし | 801 | 浅い | しっかり | – | 途中まで（不確か） | pulled up by t~420, left lost the sock, arms never release, stopped at 801 |
| 14:05 | m13bin_normal_10cm_01 | 10 | なし | 699 | しっかり | しっかり | – | 完了 | dressed at t330, second round of motions afterwards |
| 14:08 | m13bin_normal_10cm_02 | 10 | なし | 392 | しっかり | しっかり | – | 完了 |  |
| 14:10 | m13bin_normal_5cm_01 | 5 | なし | 632 | しっかり | しっかり | – | 完了 |  |
| 14:13 | m13bin_normal_5cm_02 | 5 | なし | 467 | しっかり | しっかり | – | 完了（不確か） | right touch rule says empty (cos .88, norm 17000) but the image shows both sides pulled up |
| 14:15 | m13bin_normal_15cm_01 | 15 | なし | 1200 | 空振り | しっかり | 左185 | 途中まで | right pulls alone |
| 14:53 | m13bin_normal_15cm_02 | 15 | なし | 508 | しっかり | しっかり | – | 完了 |  |
| 14:55 | m13bin_normal_15cm_03 | 15 | なし | 350 | 空振り | しっかり | 左開かず | 途中まで | right pulls alone; stopped at 350 before release |
| 14:58 | m13bin_normal_10cm_03 | 10 | なし | 746 | しっかり | 空振り | 右174 | 途中まで | left pulls alone, again in the second round |
| 15:00 | m13bin_normal_10cm_04 | 10 | なし | 398 | しっかり | しっかり | – | 完了 |  |
| 15:03 | m13bin_normal_5cm_03 | 5 | なし | 439 | しっかり | しっかり | – | 完了 |  |
| 15:05 | m13bin_normal_5cm_04 | 5 | なし | 459 | しっかり | しっかり | – | 完了 |  |
| 15:19 | m13r2bin_normal_10cm_01 | 10 | 1 | 833 | 空振り | 空振り | 左83, 右25 | 途中まで | rounds 2 and 3: right pulls alone |
| 15:22 | m13r2bin_normal_10cm_02 | 10 | 1 | 377 | しっかり | しっかり | – | 完了 |  |
| 15:39 | m13r2bin_normal_10cm_03 | 10 | 1 | 1200 | しっかり | 空振り | 右123 | 途中まで | left pulls alone |
| 15:56 | m13r2bin_normal_15cm_01 | 15 | 1 | 1200 | 空振り | 空振り | 左111, 右61 | 途中まで | round 4: both hold and pull the edge out of view (t990), right slips at the end |
| 15:59 | m13r2bin_normal_15cm_02 | 15 | 1 | 446 | しっかり | しっかり | – | 完了 |  |
| 16:01 | m13r2bin_normal_15cm_03 | 15 | 1 | 409 | しっかり | しっかり | – | 完了 |  |
| 16:03 | m13r2bin_normal_15cm_04 | 15 | 1 | 1200 | 空振り | 空振り | 左122, 右59 | 不可 |  |
| 16:07 | m13r2bin_normal_10cm_04 | 10 | 1 | 1200 | 空振り | 空振り | 左107, 右31 | 途中まで | round 3: left pulls alone |
| 16:10 | m13r2bin_normal_10cm_05 | 10 | 1 | 1200 | 空振り | 空振り | 左120, 右68 | 不可 | 13 closes, all empty |
| 16:14 | m13r2bin_normal_5cm_01 | 5 | 1 | 383 | しっかり | しっかり | – | 完了 |  |
| 16:16 | m13r2bin_normal_5cm_02 | 5 | 1 | 416 | 浅い | しっかり | – | 途中まで | left slips at t~250, right pulls alone (3.4 s stall in this run) |
| 16:18 | m13r2bin_normal_5cm_03 | 5 | 1 | 408 | しっかり | しっかり | – | 完了 |  |

## ⑬ の左の最初の空振り（7/23、10・15cm のみでは 7/16）の原因調べ

使用者の確認：⑬ の試験中、靴下の置き方や左手側で変えたことはない。
gap.py（画像の位置）→ replay.py（CPU で同じ記録を両モデルに入れる。開ループ）→ replay_an.py → approach.py。値は out/gap.csv、out/replay.csv、out/replay.txt、out/approach.txt、確認図は out/zoom/gap_check.jpg。

- 靴下の最初の位置に、モデル差・空振りとの関係・試行順のずれは見られない（10〜15cm、小標本）。
- 閉じ始めの左手は ⑬ のほうが靴下の縁から約 5 px 手前（中央値 −64.5 対 −59.5、p=0.008）。空振り・浅い把持は −68、しっかりは −60.5（p=0.009）。ただし ⑬ の中だけでは、空振りと成功の差は確かでない。
- 閉じる前の 10 ステップの前進は ⑬ 2.5 px、④ 8 px。動いている途中で閉じたのではなく、手前で止まってから閉じている。指令と実測の差は両モデルとも約 1 px。
- 再計算は記録された指令と一致（差 0.0 度）。同じ画像と姿勢を入れると、近づき始め（〜60 ステップ）は ⑬ のほうが前進の計画が 2〜4 px 小さい。閉じる直前では両モデルの計画した位置に差がない。
- 1 台のカメラなので奥行きと高さは分からない。順運動学は検証されていないため使っていない（画像への線形の当てはめだけ使用）。
