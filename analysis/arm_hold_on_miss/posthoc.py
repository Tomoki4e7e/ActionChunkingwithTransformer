"""Chosen AFTER seeing gate.txt; explanation only, no pass/fail."""
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): from analyse import *
out=[]
rng=np.random.default_rng(0); res={c:[[],[]] for c in ('1.0','0.9','0.8','0.7','0.6','0.5','0.3','0.0','G1','G1 shuffled in time')}
J=[*range(7),*range(9,16)]
for f in sorted((OUT/'plans').glob('demo_*.npz')):
    z=dict(np.load(f)); S,t=z['S'],z['t']; g={s:gates(z,s) for s in 'LR'}; h=E[E.ep==f.stem].hands.values
    for c in res:
        p=z['p13'].astype(float).copy(); perm=rng.permutation(len(t))
        for s in 'LR':
            x=S[t][:,None,ARM[s]]; k=g[s]['G1'] if c=='G1' else g[s]['G1'][perm] if c[:2]=='G1' else np.full(len(t),float(c)); p[...,ARM[s]]=x+k[:,None,None]*(p[...,ARM[s]]-x)
        e=[np.rad2deg(np.abs(p[j,:min(30,len(S)-1-q)][:,J]-S[q+1:q+1+min(30,len(S)-1-q)][:,J]).mean()) for j,q in enumerate(t)]; e=np.array(e); res[c][0].append(e); res[c][1].append(e[h==2])
say('demo arm error of ⑬ scaled by g (all frames, two-hand frames):'); [say(f'  g = {c}:',*[round(np.concatenate(v).mean(),2) for v in r]) for c,r in res.items()]
for s in 'LR':
    a,b=em[em.side==s],gr[gr.side==s]; say(s,'false holds on grasps',{G:f"{b[G+'_hold'].sum()}/{len(b)}" for G in ('G1','G2')},'misses held',{G:f"{a[G+'_hold'].sum()}/{len(a)}" for G in ('G1','G2')},'effective speed on grasps',{G:round(b[G+'_num'].sum()/b.den.sum(),2) for G in ('G1','G2')})
for lo,hi in ((6,30),(30,50),(40,70),(60,100)):
    w=F[(F.k>=lo)&(F.k<=hi)].groupby(['i','side','label'])[['G1','G2']].median().reset_index()
    say(f'k {lo}-{hi} AUC',{(s,G):(round(auc(w[(w.side==s)&(w.label=="empty")][G],w[(w.side==s)&(w.label=="grasp")][G]),2)) for s in 'LR' for G in ('G1','G2')},'n',w.groupby(['side','label']).size().to_dict())
for G in ('G1','G2'):
    b,c=em[G],gr[G]; say(G,'threshold sweep: misses below / grasps below',{x:(round((b<x).mean(),2),round((c<x).mean(),2)) for x in (.05,.1,.2,.3,.5)})
(OUT/'posthoc.txt').write_text('\n'.join(out)+'\n')
r={c:[[],[]] for c in (1.,.7,.5,.3)}
for f in sorted((OUT/'plans').glob('demo_*.npz')):
    z=dict(np.load(f)); S,t=z['S'],z['t']; h=E[E.ep==f.stem].hands.values
    for c in r:
        x=S[t][:,None,:18]; p=x+c*(z['p4'].astype(float)-x)
        e=np.array([np.rad2deg(np.abs(p[j,:min(30,len(S)-1-q)][:,J]-S[q+1:q+1+min(30,len(S)-1-q)][:,J]).mean()) for j,q in enumerate(t)]); r[c][0].append(e); r[c][1].append(e[h==2])
say('④ scaled the same way:',{c:[round(np.concatenate(v).mean(),2) for v in q] for c,q in r.items()}); (OUT/'posthoc.txt').write_text('\n'.join(out)+'\n')
