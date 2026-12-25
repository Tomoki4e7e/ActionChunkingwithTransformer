"""Labels from the recorded frames (contact sheets read under shuffled numbers, then zoom crops). L1/R1 = first close:
firm / shallow (some cloth, slips or drags) / miss / none (never closed). dressed: yes = both hands pulled the opening up beyond the top of the frame and released;
part = pulled up on one side or not finished; no. first_unfix = what the first two-hand cycle lacked. sure: * = uncertain label."""
T='''m4r2bin_normal_5cm_01|firm|miss|no||right closes 9x empty in place, left keeps holding
m4r2bin_normal_5cm_02|firm|shallow|no||right pulls to ~t230, slips (heel), opens at t245, then 2 empty closes in place
m4r2bin_normal_10cm_01|firm|miss|no||right closes 12x empty in place, left keeps holding
m4r2bin_normal_10cm_02|firm|firm|yes||
m4r2bin_normal_5cm_03|firm|firm|yes||
m4r2bin_normal_5cm_04|firm|firm|yes||dressed at t260, then more motions until step 1200
m4r2bin_normal_15cm_01|firm|firm|yes||
m4bin_normal_10cm_01|firm|firm|yes||
m4bin_normal_10cm_02|firm|miss|no||right stays closed empty, arms stand still
m4bin_normal_10cm_03|firm|miss|no|*|right stands at the edge without pulling; label from touch pattern (cos .94) and no motion of the edge
m4bin_normal_10cm_04|firm|none|no||right waits open at the edge, never closes, stopped at step 274
m4bin_normal_10cm_05|firm|miss|no||right stays closed empty
m4bin_normal_5cm_01|firm|firm|yes||
m4bin_normal_5cm_02|shallow|none|no||left drags the sock off the foot; right closes only at t445, empty
m4bin_normal_5cm_03|firm|firm|yes||
m4bin_normal_15cm_01|firm|firm|yes||
m4bin_normal_15cm_02|shallow|firm|part|*|pulled up by t~420, left lost the sock, arms never release, stopped at 801
m13bin_normal_10cm_01|firm|firm|yes||dressed at t330, second round of motions afterwards
m13bin_normal_10cm_02|firm|firm|yes||
m13bin_normal_5cm_01|firm|firm|yes||
m13bin_normal_5cm_02|firm|firm|yes|*|right touch rule says empty (cos .88, norm 17000) but the image shows both sides pulled up
m13bin_normal_15cm_01|miss|firm|part||right pulls alone
m13bin_normal_15cm_02|firm|firm|yes||
m13bin_normal_15cm_03|miss|firm|part||right pulls alone; stopped at 350 before release
m13bin_normal_10cm_03|firm|miss|part||left pulls alone, again in the second round
m13bin_normal_10cm_04|firm|firm|yes||
m13bin_normal_5cm_03|firm|firm|yes||
m13bin_normal_5cm_04|firm|firm|yes||
m13r2bin_normal_10cm_01|miss|miss|part||rounds 2 and 3: right pulls alone
m13r2bin_normal_10cm_02|firm|firm|yes||
m13r2bin_normal_10cm_03|firm|miss|part||left pulls alone
m13r2bin_normal_15cm_01|miss|miss|part||round 4: both hold and pull the edge out of view (t990), right slips at the end
m13r2bin_normal_15cm_02|firm|firm|yes||
m13r2bin_normal_15cm_03|firm|firm|yes||
m13r2bin_normal_15cm_04|miss|miss|no||
m13r2bin_normal_10cm_04|miss|miss|part||round 3: left pulls alone
m13r2bin_normal_10cm_05|miss|miss|no||13 closes, all empty
m13r2bin_normal_5cm_01|firm|firm|yes||
m13r2bin_normal_5cm_02|shallow|firm|part||left slips at t~250, right pulls alone (3.4 s stall in this run)
m13r2bin_normal_5cm_03|firm|firm|yes||'''
import pandas as pd
L=pd.DataFrame([r.split('|') for r in T.split('\n')],columns=['run','L1','R1','dressed','uncertain','note'])
