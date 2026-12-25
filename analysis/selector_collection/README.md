# 予測の選び方を変えた実機記録の準備（2026-12-24）
手順書は docs/real_robot_selector_collection.md、制御は src/rt_control_ACT_collect.py、テストは tests/test_selector_collection.py。実機は動かしていない。
- replay.py：記録済みの ④ を本物のループで再生（identity / varied / timing）→ out/identity.txt, out/timing.txt
- stats.py [区間の長さ] → summary.py [同]：候補と平均の差、期待回数 → out/stats.txt（10）, out/stats_30.txt（30）
- check_run.py：実機の記録の確認。labels_template.csv：手書きラベルの表
