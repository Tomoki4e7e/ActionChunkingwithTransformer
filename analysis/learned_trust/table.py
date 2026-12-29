import pandas as pd,glob,sys; pd.set_option('display.width',250,'display.max_columns',40)
d=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(('out/r3_*.csv' if 'r3' in sys.argv else 'out/r2_*.csv' if 'r2' in sys.argv else 'out/r_*.csv')))]); d['a_all']=d.trial_opens+d.other_opens+d.old_opens
k='name p_opens p_stay p_arm d_ontime d_wrong rob_ontime rob_wrong | trial_opens trial_stay trial_ontime other_ontime other_opens other_stay old_opens trial_wrong other_wrong trial_armmiss trial_arm'.replace('|','').split(); print(d[[x for x in k if x in d]].round(1).to_string(index=False))
