"""agg_compare.py's selfclose and demos on the CPU with more time constants; results only in this folder."""
import os,sys,time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; sys.path.insert(0,str(ROOT/'analysis/modality_gate'))
import torch; torch.set_num_threads(4)
torch.Tensor.cuda=lambda s,*a,**k:s
def cpu(f): return lambda *a,**k:f(*a,**{**k,**({'device':'cpu'} if k.get('device')=='cuda' else {})})
torch.zeros,torch.as_tensor=cpu(torch.zeros),cpu(torch.as_tensor)
import agg_compare as AC
E=AC.E; lp=E.load_policy; E.load_policy=lambda c,dev,**k:lp(c,'cpu',**k); AC.HERE=HERE
base=dict(AC.RULES); R={'tau50':50.,'tau20':20.,'tau10':10.,'tau7':7.,'tau5':5.,'tau3':3.}
sys.path.insert(0,str(HERE)); from rule import Tas; AC.RULES={f'tas{s}':(lambda s=s:Tas(s)) for s in range(3)}
p=E.Policy(ROOT/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt'); t=time.time()
if sys.argv[1]=='selfclose': d=AC.selfclose(p,'tas')
else: d=AC.demos(p,'tas')
print('done',sys.argv[1],round(time.time()-t))
