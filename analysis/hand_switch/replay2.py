"""Runs of 12-24 (gripper rule on; the empty hand opened by itself): opening after key 1, closing again after key 0, and the heel. -> out/replay2.txt"""
import io,contextlib; from replay import *
L=[]; say=lambda s:(print(s,flush=True),L.append(s))
def quiet(*a,**k):
    with contextlib.redirect_stdout(io.StringIO()): return go(*a,**k)
e=pd.read_csv(R/'analysis/common_anomaly/out/events.csv'); m=e[(e.kind=='miss R')&e.run.str.startswith('eval_m4r2bin_m4r2_trial')]
ev=[]
for x in m.itertuples():
    if plans(x.run) is None: continue
    w=table(x.run).observed_16.to_numpy(); o=next((t for t in range(x.t,len(w)) if w[t]>.035),None)
    if o is None or o-x.t<8: continue
    c=next((t for t in range(o,len(w)) if w[t]<.025),None); ev.append((x.run,x.t,o,c))
say(f'12-24 first right misses: {len(ev)}; closed for {np.median([o-t for _,t,o,_ in ev]):.0f} steps, open again for {np.median([c-o for *_,o,c in ev if c]):.0f} steps before the next close')
for k in (.1,.2,.3,.5,1.,np.inf):
    n=big=tot=0; lag=[]; stay=[]; mx=0
    for r,t,o,c in ev:
        # key 1 five steps after the close, key 0 ten steps after the hand is seen open (reaction 1 s)
        a,rows,_=quiet(r,k,{t+5:'1',o+10:'0'}); n+=(a[t+5:o+4,16]>.035).any()
        b,_,_=quiet(r,k,{t+5:'1'})
        ch=np.rad2deg(np.abs(np.diff(np.array([z[28:46] for z in rows])[t+5:o+30][:,ARMS],axis=0))).max(1); big+=(ch>2).sum(); tot+=len(ch); mx=max(mx,ch.max())
        if c:
            s=slice(o+10,min(c+31,len(a)))
            f=lambda y:next((i+o+10-c for i,v in enumerate(y[s,16]) if v<.025),np.nan)
            lag.append(f(a)); stay.append(f(b))
    g=lambda v:f'{np.isfinite(v).sum()}/{len(v)}, {np.nanmedian(v):+.0f} steps from the recorded close'
    say(f'K={k}: asks to open before the recorded opening {n}/{len(ev)} | closes again: key 0 pressed {g(lag)}; key 0 never pressed {g(stay)} | uncapped change >2 deg {100*big/tot:.1f} % (max {mx:.1f})')
say('heel, key 1 pressed 50 steps into the stall, both hands, height of the command minus height of the recorded hand (mm, mean over steps after the key) and lowest gripper command')
for r,a,b in [('eval_m4r2bin_m4r2_trial_5cm_09',250,1100),('eval_m4r2bin_m4r2_trial_10cm_01',300,1100),('eval_m4r2bin_m4r2_trial_15cm_07',250,700)]:
    d=table(r); S=d[COLS].to_numpy(); h=lambda q:(pos(q[...,:7],'L')[...,2]+pos(q[...,9:16],'R')[...,2])/2
    for k in (0,.2,.3,.5,1.):
        c,rows,_=quiet(r,k or .5,{} if k==0 else {a+50:'1'}); dz=h(c)-h(S); f=lambda i,j:dz[a+50+i:a+50+j].mean()
        say(f'  {r[-7:]} {"no key" if k==0 else f"K={k}"}: steps 5-20 {f(5,20):+.0f}, 20-50 {f(20,50):+.0f}, 50-150 {f(50,150):+.0f} | asks to open a hand: {bool((c[a+50:a+200][:,[7,16]]>.035).any())}')
(OUT/'replay2.txt').write_text('\n'.join(L)+'\n')
