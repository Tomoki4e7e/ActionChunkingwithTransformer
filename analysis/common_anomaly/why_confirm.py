import sys; sys.argv=['x','none']; __file__='touch_only.py'; exec(open('touch_only.py').read().split("if __name__")[0])
for c in 'RL':
    k=f'X_touch_{c}'; g=V[V.kind=='miss '+c]; N=[r for r in H.index if H.outcome[r]=='dressed' and H.L[r]=='grasp' and H.R[r]=='grasp' and r not in sl and H.held[r]<=200]; at=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv'); at=at[(at.n==1)&(at.side==c)].set_index('run').close
    for nm,t in (('before 12-24',False),('12-24',True)):
        q=g[g.run.map(tri)==t]; dur=(q.end-q.t); p=np.array([np.median(X['real__'+e.run][k][e.t+3:min(e.t+13,e.end)]) for e in q.itertuples()]); z=np.array([np.median(X['real__'+r][k][int(at[r])+3:int(at[r])+13]) for r in N if tri(r)==t]); print(c,nm,'n',len(q),'closed for steps: median',dur.median(),'share <= 14:',round((dur<=14).mean(),2),'| shortfall in the window: miss',np.round(np.median(p),2),'grasp',np.round(np.median(z),2),'AUC',round((p[:,None]>z).mean(),2))
