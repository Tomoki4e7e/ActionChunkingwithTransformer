"""Did the robot trials of 12-23 slow the ⑫b training? tqdm elapsed times in the log + run start/end -> printed"""
import re,glob,os,json,datetime as D,numpy as np
at=lambda s:D.datetime.fromisoformat('2026-12-23T'+s).astimezone(); R=[]
for f in glob.glob('output/online/eval_m*/run.json'):
    j=json.load(open(f)); st=next((j[k] for k in j if 'start' in k),None); a=D.datetime.fromisoformat(st); a=(a.replace(tzinfo=D.timezone.utc) if a.tzinfo is None else a).astimezone(); b=D.datetime.fromtimestamp(os.path.getmtime(f.replace('run.json','inference.csv'))).astimezone()
    if 0<(b-a).total_seconds()<600: R.append((a,b))
s=open('log/sock_v4/m12b_arm_weight.log',errors='ignore').read(); P=sorted({(sum(int(x)*60**i for i,x in enumerate(reversed(e.split(':')))),int(a)) for a,e in re.findall(r'\| (\d+)/16001 \[([\d:]+)<',s)}); t,e=np.array(P).T
i=np.r_[True,np.diff(e)>0]; t,e=t[i],e[i]; end=D.datetime.fromisoformat('2026-12-23 20:57:35').astimezone(); t0=end-D.timedelta(seconds=int(t[-1])+5); print('first epoch about',t0.time(),'runs',len(R))
# windows of 60 s: s/epoch, class by overlap
T=np.arange(0,t[-1]-60,60); s_=60/(np.interp(T+60,t,e)-np.interp(T,t,e)); on=np.array([sum(max(0,(min(b,t0+D.timedelta(seconds=int(x)+60))-max(a,t0+D.timedelta(seconds=int(x)))).total_seconds()) for a,b in R) for x in T])/60; w=np.array([t0+D.timedelta(seconds=int(x)) for x in T])
def p(n,m): 
    v=s_[m]; print(f'{n}: n {len(v)} min, s/epoch median {np.median(v):.3f} [{np.percentile(v,25):.3f}, {np.percentile(v,75):.3f}] mean {v.mean():.3f}' if len(v) else n+': none'); return v
rng=lambda a,b:(w>=at(a))&(w<at(b))
A=rng('13:00','14:00')|rng('14:05','15:05')
x=p('(a) runs only, >= 50 % of the minute',A&(on>=.5)); y=p('(b) gaps in the same hours, < 5 %',A&(on<.05)); p('(b) 12:00-13:00 before the runs',rng('12:00','13:00')); p('(b) 15:05-15:10',rng('15:05','15:10'))
p('(c) 15:10-16:15 runs + evaluation, run minutes',rng('15:10','16:15')&(on>=.5)); p('(c) same, gap minutes',rng('15:10','16:15')&(on<.05)); p('(d) 19:00-20:50, no robot',rng('19:00','20:50')); 
for h in range(12,21): p(f'   {h}:00-{h+1}:00',rng(f'{h}:00',f'{h}:59'))
G=np.random.default_rng(0); b=[np.median(G.choice(x,len(x)))/np.median(G.choice(y,len(y)))-1 for _ in range(4000)]; print('change (a)/(b) in the same hours %.1f %% [%.1f, %.1f]'%(100*(np.median(x)/np.median(y)-1),*(100*np.percentile(b,[2.5,97.5])))); print('share of the hours with a run going',on[A].mean().round(2))
