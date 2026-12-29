"""ImageNet ResNet-18 layer-3 features of every camera frame, 4x5 grid -> cache/img/<name>.npy (T, 20*256, float16).   usage: img_feats.py demo|real i n"""
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path; R=Path(__file__).resolve().parents[2]; OWN=Path(__file__).resolve().parent; os.chdir(R)
import numpy as np,pandas as pd,torch,torchvision,cv2; torch.set_num_threads(2); cv2.setNumThreads(1)
from concurrent.futures import ThreadPoolExecutor
m=torchvision.models.resnet18(weights='IMAGENET1K_V1').eval().cuda().half(); m=torch.nn.Sequential(*list(m.children())[:7]); mu=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]; sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
@torch.inference_mode()
def enc(x): x=torch.from_numpy(np.stack(x)).cuda().permute(0,3,1,2).float().div(255); return torch.nn.functional.adaptive_avg_pool2d(m(((x-mu)/sd).half()),(4,5)).flatten(1).half().cpu().numpy()
kind,i,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); jobs=[]
if kind=='demo':
    for s in ('train','test','eval'):
        d=R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb'/s; I=np.load(d/'camera_right.npy',mmap_mode='r'); L=np.diff(np.load(d/'episode_end.npy'),prepend=0)
        for j,e in enumerate(pd.read_csv(d/'episodes.csv').episode): jobs.append((e,L[j],lambda t,I=I,j=j:np.asarray(I[j,t])))
else:
    for r in pd.read_csv(OWN/'runs.csv').run:
        p=R/'output/online'/r; st=pd.read_csv(p/'inference.csv',usecols=['step']).step.to_numpy(); jobs.append((r,len(st),lambda t,p=p,st=st:cv2.cvtColor(cv2.imread(str(p/'inputs'/f'{int(st[t]):06d}.png')),cv2.COLOR_BGR2RGB)))
with ThreadPoolExecutor(3) as ex:
    for nm,T,f in jobs[i::n]:
        o=OWN/f'cache/img/{nm}.npy'
        if o.is_file(): continue
        np.save(o,np.concatenate([enc(list(ex.map(f,range(a,min(a+128,T))))) for a in range(0,T,128)]))
