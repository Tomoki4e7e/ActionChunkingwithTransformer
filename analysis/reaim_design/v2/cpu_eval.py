"""All ⑮ comparisons on the CPU only, in ONE process: the robot controller shares nothing but memory with it (no CUDA start, no GPU load).
cpu_eval.py <name> <ckpt> [only,these,steps]     Imports happen once; every step runs in a fork. The scripts are unchanged: 'cuda' is redirected to the CPU here.
Without a list, a step with its marker in out/<name>_steps/ is skipped, so a restart continues where it stopped."""
import os,sys,time,runpy,contextlib
from pathlib import Path
GPU=os.environ.get('EVAL_GPU')=='1'     # only when no robot trial runs: no redirect to the CPU
if not GPU: os.environ['CUDA_VISIBLE_DEVICES']=''
N=int(os.environ.setdefault('OMP_NUM_THREADS','2'))
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]=str(N)
import numpy as np,pandas as pd,scipy.signal,torch,torchvision,cv2
from torch.overrides import TorchFunctionMode
cv2.setNumThreads(1); torch.set_num_threads(N); torch.set_num_interop_threads(1); torch.set_num_threads=lambda n:None
V=Path(__file__).resolve().parent; R=V.parents[2]; G=R/'analysis/modality_gate'; PA=R/'analysis/progress_act/out'
def cpu(v): return torch.device('cpu') if (isinstance(v,str) and v.startswith('cuda')) or (isinstance(v,torch.device) and v.type=='cuda') else v
class OnCPU(TorchFunctionMode):
    def __torch_function__(self,f,types,args=(),kw=None):
        if f is torch.Tensor.cuda: return args[0]
        return f(*(cpu(a) for a in args),**{k:cpu(v) for k,v in (kw or {}).items()})
def steps(n,c):
    A=str(G/'agg_compare.py'); E=str(G/'eval_act.py'); S=str(V/'slope_act.py'); D=str(V/'d1.py')
    return [('slope',S,['infer',n,c],{}),('slope_report',S,['report'],{}),
            ('M14_hold',A,[c,n,'M14','raw,plain,ref'],{'TOUCH':'hold'}),('M14_vary',A,[c,n,'M14','raw,plain,ref'],{'TOUCH':'vary'}),
            ('T',A,[c,n,'T','raw,plain,ref'],{}),('demos',E,['demos',c,n],{}),('reach',E,['reach',c,n],{}),
            ('reach_common',str(G/'reach_common.py'),[f'④={PA}/m4_reach_common_reach.csv',f'⑮={PA}/{n}_reach.csv'],{}),
            ('d1',D,['infer',n,c],{}),('d1_score',D,['score',n],{}),('stall',str(G/'stall_m14.py'),[n,'1','ens','raw'],{'CKPT':c,'SKIP':'2'})]
def main():
    n,c=sys.argv[1],str(Path(sys.argv[2]).resolve()); only=sys.argv[3].split(',') if len(sys.argv)>3 else None; K=V/'out'/f'{n}_steps'; K.mkdir(exist_ok=True); bad=0
    for nm,f,a,e in steps(n,c):
        if (nm not in only) if only else (K/nm).exists(): continue
        t=time.time(); print(f'== {nm} {time.strftime("%H:%M:%S")}',flush=True); p=os.fork()
        if p==0:
            code=0
            try:
                os.environ.update(e); sys.argv=[f]+a; sys.path[0]=str(Path(f).parent)
                with (contextlib.nullcontext() if GPU and nm!='stall' else OnCPU()): runpy.run_path(f,run_name='__main__')
            except SystemExit as x: code=int(bool(x.code))
            except BaseException:
                import traceback; traceback.print_exc(); code=1
            sys.stdout.flush(); sys.stderr.flush(); os._exit(code)
        s=os.waitstatus_to_exitcode(os.waitpid(p,0)[1]); bad+=s!=0; print(f'-- {nm} {"ok" if s==0 else f"FAILED {s}"} {time.time()-t:.0f} s',flush=True)
        if s==0 and not only: (K/nm).touch()
    return bad
if __name__=='__main__': sys.exit(main())
