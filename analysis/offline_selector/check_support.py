from data import *
eps=load(); rows=[]
for e in eps:
    if not e['real'] and e['src']=='demo_train': continue
    g='m4 plain' if 'eval_m4bin' in e['name'] else 'm4 r2' if 'eval_m4r2' in e['name'] else 'm13' if 'eval_m13' in e['name'] else e['src'] if not e['real'] else ('staged ' if e['staged'] else '')+('off16k' if 'off16k' in e['name'] else 'ss16k & older')
    a,k=e['act'][60:-10],e['cand'][60:-10]; cl=[q['close'] for q in e['closes']]; first=min(cl) if cl else e['T']; ph=np.arange(60,e['T']-10)<first
    for nm,m in (('reach',ph),('after',~ph)):
        if m.any(): rows.append(dict(g=g,ph=nm,n=m.sum(),logged=5*np.sqrt((a[m,:14]**2).mean(1)).mean(),**{f'd_{NAMES[i]}':5*np.sqrt(((k[m,i,:42]-a[m,:42])**2).mean(1)).mean() for i in range(6)},**{f'd1_{NAMES[i]}':5*np.sqrt(((k[m,i,:14]-a[m,:14])**2).mean(1)).mean() for i in (0,1)},**{f'lead_{NAMES[i]}':5*np.sqrt((k[m,i,:14]**2).mean(1)).mean() for i in range(6)}))
d=pd.DataFrame(rows); print(d.groupby(['g','ph']).mean().round(2).to_string())
