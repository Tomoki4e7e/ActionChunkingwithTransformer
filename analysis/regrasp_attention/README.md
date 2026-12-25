# After an empty close, does the image attention follow the sock opening, and does the arm plan use it? (criteria written 2026-12-23 ~21:50 JST before any model output)
Data: all 2026-12-23 runs in which a hand closed empty, opened and closed again: 12 runs, 31 pairs (at most the first two pairs per hand; events.py). Model = the one that ran.
Phases per pair: A20 / A = 20 / 5 steps before the empty close, C = 10 steps after opening (arm moving away), D20 / D = 20 / 5 steps before the next close.
Reference G20 / G = 20 / 5 steps before the first closes of the 21 runs in which both first grasps were firm.
Opening = lower edge of the bare leg on the sock (opening.py, colour rule), checked by eye on 123 frames: 119 found, none misplaced (ends sometimes cut by <= 10 px); 1 frame has the opening outside
the image, 3 have the sock pulled down to the toes (set by hand). Opening = centre of that edge; "hand's end" = its left / right end.
Measures (attention grid is 8 x 10 cells of 30 x 32 px; the encoder mixes cells, so attention is not a proof of use):
 1 decoder layer-1 cross-attention of the first 20 queries (raw, and rolled through the encoder), 2 backbone feature strength (mean |activation| of the last map).
   Near opening = within 24 px of the edge line. lift = share of attention there / share of area. Peak distance = peak cell centre to the nearest point of the edge.
 3 linear read-out of the opening position from the backbone's last feature map, fitted on the 100 training demos (same opening rule), tested on unseen demos and the robot frames;
   compared with a read-out from the 14 arm joints alone.
 4 plan test: (a) leg + sock moved in the image by +-12 px (x) / +-10 px (y), state unchanged: gain = change of the hand's planned position 30 steps ahead / shift;
   (b) opening region covered vs same-size control regions: change of the planned position (px).
Reading: "looks at it" lift >= 1.5; "follows it" correlation of attention centre and opening >= .5 AND the peak is closer than a fixed point (mean peak of the other runs);
"encoder knows it" read-out error on robot frames <= 6 px and correlation >= .8; "plan uses it" gain >= .5. After a miss (D20, D, C) compared with first approach (A20, G20).

## 結果 (12-23)
追加した確認 (run2.py, score2.py, offset.py) は最初の結果を見た後に決めたもの。
- 注目の重なり: エンコーダ反応の lift は 1.7〜3.1 (基準 1.5 以上) だが、最も強い点は開口から 36〜83 px で、固定点 (11〜37 px) より遠く、「追っている」の基準は不合格。デコーダの参照先は ⑬ .4〜.5 / ④ .9〜1.3 で「見ている」も不合格。
- 位置の読み出し (画像特徴): 未学習デモ 3.2〜3.4 px, 初回把持 3.5〜3.8 px, 空振り後 ④ 9.4 (靴下がずれた 5cm_02 を含む), ⑬ 7.3 px。関節だけでは 8〜12 px。詳細 out/probe.txt。
- 読み出しは合成シフトに .05〜.38 しか反応しない (特に横): 開口以外の手がかり (手の写り方など) も使っている可能性、または加工画像の不自然さ。
- 計画の追従 (y, 閉じる直前, 30 ステップ先, 画像上): ⑬左 初回 1.66→再接近 1.47, ⑬右 .37→.36, ④右 .22→.27 (中央値)。横 x は全条件 0〜.2。デモの実際の傾きは y 左 .61 / 右 .90。
- 開き直した直後 (C) は ⑬ で低い (左 .42, 右 .04)。
- 実際の手と開口のずれ: 空振り→次の閉じで ⑬左 8.5→10.6, ⑬右 6.9→6.7, ④右 10.8→15.5 px。3 px 以上良くなったのは 31 組中 5。
- ④ の空振り後は右手 6 組・4 回だけ。
- 空振り後の読み出しは「知っている」の基準 (≤6 px かつ相関 ≥.8) を満たさない: ⑬ 7.3 px (関節 12.0, 定数 8.8), ④ 9.4 px (関節 9.2)。⑬ は開き直した直後 13.4, 次に閉じる直前 6.6 px。

## 追加: 成功した場合 (12-23, succ.py / score3.py / probe2.py / figs3.py)
対象: 着衣に成功した 21 回 (④ 8, ⑬ 13), 未学習デモ 15。爪先は関節→画像の当てはめ + 10/−8 px (目視確認; 引き上げ中は 10〜15 px 高く出るので使わない)。クエリは腕とグリッパーで共通なので、分けられるのは ⑬ の 2 回のデコードだけ。
- 参照先 (デコーダ) の最大点が開口・爪先から 24 px 以内: ④ 0/32, ⑬ 1/52 (偶然 .07)。最良のヘッドでも固定の 1 マスに負ける。エンコーダ反応 ④ .41, ⑬ .21。
- 1 マスずつ隠して手の計画が最も動く場所が開口か爪先: ④ .47, ⑬ .40 (偶然 .07)。注目を誘導した以前のモデル (off_nogeom, 損失 .05; 同じ画像を見せただけ) は参照先 .91, 隠す .75。
- 爪先の読み出し 3.2〜7.2 px。
- 成功と最初の空振りの差: はっきりしない (⑬ エンコーダ AUC .71/.60, 参照先 .47/.37, 空振り 6〜7; ④ は空振り 2 で判断不可)。
- 結論: 注目点が外れているのは成功時も同じなので、空振りの原因の証拠にはならない。
