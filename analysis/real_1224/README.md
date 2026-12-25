# 50 real runs of ④ (2026-12-24, 17:48-20:17 JST; one setting, 5 positions x 10, in increasing order of position)
runlist.py (settings, stops) -> sheets.py / mont.py (blind pictures) -> label_judged.txt (mine, frozen: out/label_judged.sha256) -> closes.py, merge.py, summary.py -> human_labels.csv (owner; notes as relayed in English) -> compare.py, risk.py. Logs only read.
- The owner's labels are the truth: 35/50 dressed (5 / 7.5 / 10 / 12.5 / 15 cm: 6 9 6 7 7). Mine agree in 48/50 classes; 12.5cm_05 and _06 were read as not dressed (just past the heel; the heel is not in the picture; in _06 I overlooked the right re-grasp). summary.txt still uses MY labels.
- Controller stops (image gap > .5 s = max_age -> reset, 30 steps without commands): 12.5cm_01 (3.6 + 3.9 s, my GPU smoke test), 10cm_06 (3.5 s, training only). None in the 15 + runs with the CPU-only evaluation beside them.
- First right miss 21/50 (12.5 cm 10/10). Dressed after it 11/21, without it 24/29 (p .03). Exactly the 11 runs that got cloth in the right hand again were dressed, 0/10 of the others. Median 13 steps to reopen; about 6 % of the right re-closes hold.
- CORRECTED: 'first right misses are not explained by a visible shift' (2.8 px) was wrong, it pooled the sock positions. Within a position, missed hands are further up the leg (regrasp/analyse.txt: AUC .81 on 12-24, .69 on earlier runs).
- Touch classes: 'empty' = finger-on-finger pattern (cos > .85). A shallow left grasp (12.5cm_01, cos .88) was counted as empty; a grip on the mannequin's skin (12.5cm_10) is counted as grasp.
- risk.py: about 7 of the 74 image-judged 'not completed' runs of labels_v2 could be the same misreading.

## regrasp/ (exploratory; about 25 features; table.py -> explore.py, first.py, analyse.py -> pre.py, pre2.py)
- 21 runs with a first right miss, 183 re-closes until the first hold. Hand within 5 mm of / behind the first miss: 8/50 held, further forward: 3/133 (cluster 95 % of the difference .03-.43). NOT replicated for earlier runs (3/28, 7/76); there, > 10 mm beyond the demos' pose at the same opening height: 2/72, else 8/30 (12-24: 5/110, 6/71).
- Little touch before the fingers move (norm < 1000): 1/74 and 2/53 held; above 10/109 and 8/51.
- 12.5 cm (10/10 missed, x +12 mm against demos) vs 15 cm (8 held at +15 mm): not explained.
- Demos with a right first miss: 5 of 140, 1 in train and that one does not regrasp.
