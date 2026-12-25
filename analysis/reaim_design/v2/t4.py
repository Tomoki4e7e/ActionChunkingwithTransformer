"""T4 (README): moved-sock runs. Predicted closing position before and after the sock moved in the same run -> out/t4.csv, t4.txt, sheet"""
from lib import *
hs=[]
for w in torch.load(OUT/'head_v1.pt'): h=Head().cuda(); h.load_state_dict(w); hs.append(h.eval())
C=runs(); z=Set(); 
for a in C[C.staged&(C.n==1)].itertuples():
    side='L' if 'missL' in a.run else 'R'
    if a.side!=side: continue
    S=real_state(a.run)
    for t in range(max(a.close-60,0),a.close,2):
        im=rimg(a.run,t); o=end_of(im,side); o2=opening(cv2.cvtColor(im,cv2.COLOR_RGB2BGR)); o2=[np.nan]*4 if o2 is None else o2; z.add(im,S[t],side,px(side,S[a.close]),ep=a.run,t=t,lead=a.close-t,ox=o[0],oy=o[1],cx=(o2[0]+o2[2])/2,cy=(o2[1]+o2[3])/2,wid=o2[2]-o2[0],label=a.label)
z.done(); m=z.m; m[['px','py']]=pred(hs,z); m['gx']=m.hx+m.px; m['gy']=m.hy+m.py; m.to_csv(OUT/'t4.csv',index=False,float_format='%.5g'); L=[]; rows=[]
for r,g in m.groupby('ep'):
    a,b=g[g.lead.between(40,60)],g[g.lead<=8]; rows.append(dict(run=r,side=g.side.iloc[0],label=g.label.iloc[0],**{f'd_{k}':b[k].median()-a[k].median() for k in ('ox','oy','cx','cy','wid','gx','gy','hx','hy')}))
d=pd.DataFrame(rows); L.append(d.round(1).to_string()); 
for s in 'LR':
    for ax in 'yx': q=d[d.side==s]; L.append(f'{s} {ax}: change of the predicted closing position per px of opening change {S3(rob_slope(q,"d_g"+ax,["d_o"+ax],grp="run"))}, of the centre {S3(rob_slope(q,"d_g"+ax,["d_c"+ax],grp="run"))} (runs {len(q)}, sd {q["d_o"+ax].std():.1f})')
print('\n'.join(L)); (OUT/'t4.txt').write_text('\n'.join(L)); T=[]
for r in d[d.side=='L'].run.tolist()[::2][:8]+d[d.side=='R'].run.tolist()[::4][:4]:
    g=m[m.ep==r]; row=[]
    for le in (50,30,14,4):
        q=g.iloc[(g.lead-le).abs().argmin()]; im=cv2.resize(rimg(r,int(q.t))[:150,60:250][:,:,::-1],None,fx=2.5,fy=2.5); f=lambda x,y:(int((x-60)*2.5),int(y*2.5)); cv2.circle(im,f(q.hx,q.hy),5,(255,120,0),-1); cv2.circle(im,f(q.gx,q.gy),7,(0,0,255),2)
        if q.ox==q.ox: cv2.circle(im,f(q.ox,q.oy),4,(0,255,255),-1)
        cv2.putText(im,f'{r[-18:]} l{int(q.lead)} {q.label}',(3,365),0,.45,(0,0,255),1); row.append(im)
    T.append(np.hstack(row))
cv2.imwrite(str(OUT/'t4_sheet1.jpg'),np.vstack(T[:6]),[1,85]); cv2.imwrite(str(OUT/'t4_sheet2.jpg'),np.vstack(T[6:]),[1,85])
