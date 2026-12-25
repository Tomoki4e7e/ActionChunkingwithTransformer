"""Run another script with a limited share of the GPU: after each outermost model call wait REST x its duration.  throttle.py <script> [args]
REST (default 3: the GPU works at most about 1/4 of the time). Results are not changed. The time is also a gap for the robot controller."""
import os,sys,time,runpy,torch
from torch.nn.modules import module as M
REST=float(os.environ.get('REST',3)); st=dict(depth=0,t=0.,busy=0.,all=time.time()); B=[]; NAMES={'DETRVAE','Joiner'}
def pre(m,a):
    if type(m).__name__ in NAMES:
        if st['depth']==0:
            if torch.cuda.is_initialized(): torch.cuda.synchronize()
            st['t']=time.time()
        st['depth']+=1
def post(m,a,o):
    if type(m).__name__ in NAMES:
        st['depth']-=1
        if st['depth']==0:
            if torch.cuda.is_initialized(): torch.cuda.synchronize()
            d=time.time()-st['t']; st['busy']+=d; B.append(d); time.sleep(REST*d)
M.register_module_forward_pre_hook(pre); M.register_module_forward_hook(post)
if __name__=='__main__':
    sys.argv=sys.argv[1:]; sys.path[0]=os.path.dirname(os.path.abspath(sys.argv[0]))
    try: runpy.run_path(sys.argv[0],run_name='__main__')
    finally: B.sort(); print(f'[throttle] {len(B)} calls, median {1e3*B[len(B)//2] if B else 0:.0f} ms, 95 % {1e3*B[int(.95*len(B))] if B else 0:.0f} ms; model busy {st["busy"]:.0f} s of {time.time()-st["all"]:.0f} s',flush=True)
