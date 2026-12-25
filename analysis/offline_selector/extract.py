"""④ (frozen) on every step of the usable runs and all 140 demos, GPU -> cache/<src>__<name>.npz
S states (T,216), C executed command (T,18; demos: next pose = substitute), P plans (T,50,18), F / F0 encoder memory (T,3,512 half: mean image token, joint+torque token, touch token)
with the real touch / with the touch replaced by its value at the episode start (for the touch-removed ablation). Resumable."""
from base import *
import time, torch; from concurrent.futures import ThreadPoolExecutor
from regrasp_reach_eval import Planner, demo_episodes, real_episodes
torch.set_num_threads(4)
if __name__=='__main__':
    guard(); pl=Planner(CK,'cuda'); keep=[]; pl.model.model.transformer.encoder.register_forward_hook(lambda m,i,o:keep.append(torch.stack([o[3:].mean(0),o[1],o[2]],1).float().half().cpu().numpy()))
    def run(S,img):
        P,F=[],[]
        for a in range(0,len(S),64): P.append(pl(list(S[a:a+64]),img[a:a+64])[...,:18].astype(np.float32)); F.append(keep.pop())
        return np.concatenate(P),np.concatenate(F)
    def go(e,C):
        f=CACHE/f"{e['src']}__{e['name']}.npz"
        if f.is_file(): return
        guard(); t0=time.time(); S=e['S']; T=len(S)
        with ThreadPoolExecutor(4) as x: img=list(x.map(e['img'],range(T)))
        P,F=run(S,img); S0=S.copy(); S0[:,36:]=S[:5,36:].mean(0); _,F0=run(S0,img)
        np.savez(CACHE/'tmp.npz',S=S,C=C.astype(np.float32),P=P,F=F,F0=F0); (CACHE/'tmp.npz').rename(f); print(e['src'],e['name'],T,round(time.time()-t0,1),flush=True)
    for s in ('train','test','eval'):
        for e in demo_episodes(DATA,s): S=e['S']; go(e,np.r_[S[1:,:18],S[-1:,:18]])
    for r in usable().run:
        e=next(real_episodes(str(ONLINE/r),1),None)
        if e is None: print('no position in the name',r); continue
        d=pd.read_csv(ONLINE/r/'inference.csv',nrows=len(e['S'])); nm=[c for c in d.columns if not c.startswith(('observed_','predicted_')) and '/' in c][:18]; go(e,d[nm].to_numpy(float))
    print('done')
