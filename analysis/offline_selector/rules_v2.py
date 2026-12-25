"""the fixed list of v2 rules (README, section v2, C): 'critic|seed|mask|keep' or a fixed candidate"""
LAMS=('0.01','0.03','0.1')
def rules():
    a=['avg','a0','b1','b2','b3','b4']; S=range(3); r=[f'RND|{s}|0|0' for s in S]+['LOS|0|1|0']+[f'{g}|0|0|{k}' for g in ('GREEDY','GREEDYarm') for k in (1,0)]+[f'SUP5-B|{s}|0|0' for s in S]
    r+=[f'R1-IQL-B{c}|{s}|{m}|{k}' for c in ['']+[f'-c{l}' for l in LAMS] for m in (1,0) for k in (1,0) for s in S]
    r+=[f'R1-IQL-B-c{l}arm|{s}|0|{k}' for l in LAMS for k in (1,0) for s in S]+[f'{n}-B{c}|{s}|0|{k}' for n in ('R1-MC','R2-IQL') for c in ('','-c0.03') for k in (1,0) for s in S]
    return a,r
def base(r): p=r.split('|'); return r if len(p)<2 else f"{p[0]} {'kept' if p[3]=='1' else 'removed'}{' MASK' if p[2]=='1' else ''}"
