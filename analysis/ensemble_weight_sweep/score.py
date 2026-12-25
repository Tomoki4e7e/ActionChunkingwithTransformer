import pandas as pd
s=pd.read_csv('out/agg_m4_selfclose.csv'); d=pd.read_csv('out/agg_m4_demos.csv'); o=['plain','tau50','tau20','tau10','tau7','tau5','tau3','ref']; r={}
for q in o:
    g=s[s.rule==q]; e={}
    for m in ('ctrl','miss','real'):
        x=g[g['mode']==m]; c=x.own_close.notna()&(x.own_close<=20); e[m+'_n']=len(x); e[m+'_closed']=int(c.sum()); e[m+'_open']=int((x.open>=0).sum())
        if m!='ctrl': e[m+'_open_med']=x.open[x.open>=0].median()
    e['close_med']=g.own_close.median(); e['close_p90']=g.own_close.quantile(.9); e['step_max']=g.step_max.max(); y=d[d.rule==q]; e['demo_wrong']=int((y.wrong_open_L+y.wrong_open_R).sum()); e['demo_step_max']=y.step_max.max() if 'step_max' in y else None; r[q]=e
t=pd.DataFrame(r).T; print(t.round(1).to_string()); open('out/summary.txt','w').write(t.round(2).to_string())
