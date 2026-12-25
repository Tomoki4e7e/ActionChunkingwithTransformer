"""Every numeric feature of feats.csv: day v evening at 12.5 cm (all 8, OLD 4), 15 cm day v 12.5 cm day, miss v hold within positions, demo range. AUC = share of pairs where the first group is larger. Exact permutation (Mann-Whitney) p, Holm over all features. -> compare.txt"""
import pandas as pd,numpy as np; from scipy.stats import mannwhitneyu as mw; from pathlib import Path
H=Path(__file__).resolve().parent; pd.set_option('display.width',250,'display.max_columns',99,'display.max_rows',300)
d=pd.read_csv(H/'feats.csv'); d['miss']=d.lab.isin(['empty','none']).astype(float); r_=d[d.src!='demo']
POST=['close','x','y','z','ax','ay','az','Lxn','Lyn','Lzn','Lx','Ly','Lz','hx','hy','relx','rely','closeL','pre']+[c for c in d if c.startswith('c_')]+[c for c in d if '-' in c]
num=[c for c in d if pd.api.types.is_numeric_dtype(d[c]) and c not in('pos','norm','miss') and r_[c].notna().sum()>40]
def cmp(a,b):
    a,b=a.dropna(),b.dropna()
    if len(a)<2 or len(b)<2 or np.ptp(np.r_[a,b])==0: return np.nan,np.nan
    u=mw(a,b,method='exact' if len(set(np.r_[a,b]))==len(a)+len(b) else 'asymptotic'); return u.statistic/len(a)/len(b),u.pvalue
def holm(p):
    p=np.asarray(p,float); o=np.argsort(np.where(np.isnan(p),9,p)); m=np.isfinite(p).sum(); q=np.full(len(p),np.nan); c=0
    for i,k in enumerate(o[:m]): c=max(c,min(1,p[k]*(m-i))); q[k]=c
    return q
g=lambda s,p:d[(d.src==s)&(d.pos==p)]; day,eve,day15,dem=g('day',12.5),g('eve',12.5),g('day',15),g('demo',12.5); old=eve[eve.run.str.startswith('old')]; R=[]
for c in num:
    a,p=cmp(day[c],eve[c]); ao,po=cmp(day[c],old[c]); a5,p5=cmp(day[c],day15[c]); row=dict(f=c,when='at close' if c in POST else 'start',day=day[c].mean(),eve=eve[c].mean(),old=old[c].mean(),d15=day15[c].mean(),auc=a,p=p,auc_old=ao,p_old=po,auc_15=a5,p_15=p5,dem_min=dem[c].min(),dem_max=dem[c].max(),day_in=dem[c].notna().any() and int(day[c].between(dem[c].min(),dem[c].max()).sum()),eve_in=int(eve[c].between(dem[c].min(),dem[c].max()).sum()))
    st=[]; 
    for P in(5,7.5,10):
        q=g('day',P); m,h=q[q.miss==1][c].dropna(),q[q.miss==0][c].dropna(); 
        if len(m) and len(h): st.append((np.mean([(x>h).mean()+.5*(x==h).mean() for x in m])*len(m)*len(h),len(m)*len(h)))
    row['auc_within']=sum(s[0] for s in st)/sum(s[1] for s in st) if st else np.nan; R.append(row)
R=pd.DataFrame(R); R['holm']=holm(R.p); R['holm15']=holm(R.p_15); R=R.sort_values('p')
o=[f'{len(R)} features ({(R.when=="start").sum()} known at the start)',R.round(3).to_string(index=False)]
o.append('\nright first misses by position and session:\n'+r_.groupby(['src','pos']).agg(n=('miss','size'),miss=('miss','sum'),yr_mean=('s_yr','mean'),yr_min=('s_yr','min'),yr_max=('s_yr','max'),yl=('s_yl','mean'),yl_min=('s_yl','min'),yl_max=('s_yl','max'),toe=('sock_toe_y','mean'),x=('x','mean'),rely=('rely','mean'),relx=('relx','mean')).round(1).to_string())
o.append('demos:\n'+d[d.src=='demo'].groupby('pos').agg(n=('miss','size'),miss=('miss','sum'),yr_mean=('s_yr','mean'),yr_min=('s_yr','min'),yr_max=('s_yr','max'),yl=('s_yl','mean'),yl_min=('s_yl','min'),yl_max=('s_yl','max'),toe=('sock_toe_y','mean'),x=('x','mean'),rely=('rely','mean'),relx=('relx','mean')).round(1).to_string())
z=r_.copy(); z['bin']=pd.cut(z.s_yl,[0,24,25,26,27.5,29,31,34,45,70]); o.append('\nmiss by left opening height at start (all 62):\n'+z.groupby(['bin','src'],observed=True).miss.agg(['sum','size']).unstack().to_string())
t='\n'.join(o); print(t); (H/'compare.txt').write_text(t+'\n')
