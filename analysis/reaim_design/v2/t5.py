"""T5 (README): which cue does the v1 head follow, how far? -> out/t5.csv, t5.txt"""
from lib import *
hs=[]
for w in torch.load(OUT/'head_v1.pt'): h=Head().cuda(); h.load_state_dict(w); hs.append(h.eval())
def swing(y0):
    """edit(): remap instead of a translation: rows above the opening move by d*y/y0"""
    import scene_shift as M
    def ed(im,mk,d,h):
        old=M._shift
        def sh(a,matrix,nearest):
            H,W=a.shape[:2]; f=np.clip(np.arange(H)/max(y0,1),0,1).astype(np.float32)[:,None]; X,Y=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32)); return cv2.remap(a,X-f*matrix[0,2],Y-matrix[1,2],cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        M._shift=sh
        try: return SS.edit(im,mk,d,h)
        finally: M._shift=old
    return ed
C=runs(); MR=masked_runs(); z=Set(); T=[]
for a in C[(C.n==1)&C.run.isin(MR)].itertuples():
    S=real_state(a.run)
    for u in (1,5,10):
        t=a.close-u; im=rimg(a.run,t); mk=MR[a.run](t); o=opening(im[:,:,::-1].copy()); G=px(a.side,S[a.close])
        if o is None: continue
        y0=(o[1]+o[3])/2; z.add(im,S[t],a.side,G,ep=a.run,lead=u,kind='base',dx=0,dy=0); row=[im]
        for kd,ds in (('rigid',[(v,0) for v in (-20,-12,-6,6,12,20)]+[(0,v) for v in (-24,-12,12,24)]),('swing',[(v,0) for v in (-20,-12,-6,6,12,20)])):
            for d in ds: i2,x2,_=shifted(im,mk,S[t],a.side,d,swing(y0) if kd=='swing' else None); z.add(i2,x2,a.side,G+d,ep=a.run,lead=u,kind=kd,dx=d[0],dy=d[1]); row+=[i2] if d==(12,0) else []
        if u==5 and len(T)<8: T.append(np.hstack([cv2.resize(i[:150,50:270,::-1],None,fx=2,fy=2) for i in row]))
z.done(); m=z.m; m[['px','py']]=pred(hs,z); b=m[m.kind=='base'].set_index(['ep','side','lead'])[['px','py']]; k=m.set_index(['ep','side','lead']).index; m['ex']=m.px.values-b.loc[k].px.values; m['ey']=m.py.values-b.loc[k].py.values; m.to_csv(OUT/'t5.csv',index=False,float_format='%.5g'); L=[]
m['rx']=m.ex/m.dx.replace(0,np.nan); m['ry']=m.ey/m.dy.replace(0,np.nan)
for s in 'LR':
    for kd in ('rigid','swing'): L.append(f'{s} x {kd}: '+' '.join(f'{d:+d}: {boot(m[(m.side==s)&(m.kind==kd)&(m.dx==d)],"rx","ep")[0]:.2f}' for d in (-20,-12,-6,6,12,20))+'  all '+S3(boot(m[(m.side==s)&(m.kind==kd)],'rx','ep')))
    L.append(f'{s} y rigid: '+' '.join(f'{d:+d}: {boot(m[(m.side==s)&(m.dy==d)],"ry","ep")[0]:.2f}' for d in (-24,-12,12,24)))
print('\n'.join(L)); (OUT/'t5.txt').write_text('\n'.join(L)); cv2.imwrite(str(OUT/'t5_sheet.jpg'),np.vstack(T),[1,85])
