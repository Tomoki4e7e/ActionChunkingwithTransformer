"""first frame of every episode (scene before the hand arrives) -> ref.npz, with the start time of robot runs"""
from rep import *; sys.path[:0]=[str(A/'slip_diagnosis')]
from regrasp_reach_eval import Planner,demo_episodes; from PIL import Image
m=Planner(CK/'policy_epoch_16000_seed_0.ckpt','cuda').model; O=R/'output/online'; o={}
@torch.inference_mode()
def fmap(f): x=torch.from_numpy(f)[None].permute(0,3,1,2).float().div(255).cuda()[:,None]; return m.model.input_proj(m.model.backbones[0](m.image_input(x)[:,0])[0][0]).half().cpu().numpy()[0]
def put(n,f,x,t): o['F_'+n]=fmap(f); o['I_'+n]=np.asarray(Image.fromarray(f).resize((f.shape[1]//4,f.shape[0]//4),Image.BOX)); o['X_'+n]=x; o['t_'+n]=t
for sp in ('train','eval','test'):
    for e in demo_episodes(R/DS,sp): put(e['name'],np.array(e['img'](0)),prep(np.asarray(e['S'])[:25])[0],0.)
c=[f'observed_{i}' for i in range(216)]
for n in load('real')[4].name.unique(): p=O/n/'inputs/000000.png'; put(n,np.array(Image.open(p).convert('RGB')),prep(pd.read_csv(O/n/'inference.csv',usecols=c,nrows=25)[c].to_numpy())[0],p.stat().st_mtime)
np.savez(SC/'ref.npz',**o); print(len(o)//4)
