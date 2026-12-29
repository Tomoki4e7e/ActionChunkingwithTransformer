import sys; sys.argv=['x','none']; src=open('round4b.py').read().split("if __name__")[0]; __file__='round4b.py'; exec(src)
z=np.random.default_rng(0).random(40)
for n in (1,3,5,8,12): assert np.allclose(low(z,n)[n-1:],[z[t-n+1:t+1].min() for t in range(n-1,40)]),n
at=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv')
for c in ('X_touch_R','X_touch_L','T_touch_R','T_touch_L','X_torque_R','X_torque_L','T_torque_R','T_torque_L','T_picture','T_joints_L','T_joints_R','X_picture'):
  for n in (1,8):
    th=np.quantile([low(X[d][c],n)[:end(X[d]['S'])].max() for d in D],.9); o=[]
    for ks in (['miss R'],['miss L'],['slip','slip (dressed)'],['heel','heel (unsure)']):
        g=V[V.kind.isin(ks)&~V.run.map(tri)]; m=[low(X['real__'+e.run][c],n)[e.t:min(e.t+(150 if ks[0]=='heel' else 40),e.end)].max() for e in g.itertuples()]; o.append(f'{np.median(m):.2f} ({np.mean(np.array(m)>th):.0%})')
    N=[r for r in H.index if H.outcome[r]=='dressed' and H.L[r]=='grasp' and H.R[r]=='grasp' and r not in sl and H.held[r]<=200 and not tri(r)]; m=np.array([low(X['real__'+r][c],n)[:end(X['real__'+r]['S'])].max() for r in N]); print(f'{c:11s} n{n} demo90 {th:.2f} | missR {o[0]} missL {o[1]} slip {o[2]} heel {o[3]} | normal {np.median(m):.2f} ({np.mean(m>th):.0%})')
