"""heel: height of the plans of the 12-24 model relative to the hand by step inside the plan -> out/heel_plan.txt"""
from pathlib import Path; src=open(Path(__file__).with_name('heel_cmd.py')).read().split("q=[row(")[0]; import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(src)
K=[0,2,5,10,20,30,40,49]; out=[]; say=lambda s:(print(s),out.append(s)); say('mean of both hands, height (mm) of the plan at step k minus the hand when the plan was made, k = '+str(K))
def prof(r,a,b):
    C=np.load(R/f'analysis/real_1224/ensemble_cause/out/{r}.npz')['C'].astype(float); h,c=hands(r); T=len(h); P=(pos(C[a:b][...,:7],'L')+pos(C[a:b][...,9:16],'R'))/2; d=P-h[a:b,None]; up=d[...,2]
    age=np.array([[np.nan if t-k<0 else 0 for k in K] for t in range(a,b)]); now=np.array([[(pos(C[t-k,k,:7],'L')[2]+pos(C[t-k,k,9:16],'R')[2])/2-h[t,2] for k in K] for t in range(max(a,49),b,3)])
    return up[:,K].mean(0),d[...,0][:,K].mean(0),now.mean(0),(c[a:b,2]-h[a:b,2]).mean(),(h[a+1:b+1,2]-h[a:b,2]).mean()*50
f=lambda v:' '.join(f'{x:+5.0f}' for x in v)
for r,a,b in [('eval_m4r2bin_m4r2_trial_5cm_09',250,1100),('eval_m4r2bin_m4r2_trial_10cm_01',300,1100),('eval_m4r2bin_m4r2_trial_15cm_07',250,700)]:
    u,x,n,c,v=prof(r,a,b); say(f'{r[-7:]} stall : plan height {f(u)} | plan up the leg {f(x)} | what plans of age k say for NOW, height minus hand {f(n)} | averaged command {c:+.1f}')
Q=[prof(r,int(H.s[r])+30,int(H.s[r]+H.held[r])-50) for r in N if (R/f'analysis/real_1224/ensemble_cause/out/{r}.npz').is_file() and H.held[r]>90]
u,x,n,c,v=[np.mean([q[i] for q in Q],0) for i in range(5)]; say(f'normal pull ({len(Q)}): plan height {f(u)} | plan up the leg {f(x)} | plans of age k for NOW {f(n)} | averaged command {c:+.1f}')
(OWN/'out/heel_plan.txt').write_text('\n'.join(out)+'\n')
