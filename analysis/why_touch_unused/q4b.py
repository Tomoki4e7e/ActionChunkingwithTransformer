"""後から: ④の重みで、触覚のトークンがどの経路でグリッパーと腕に届いているか（推論時だけ一部を遮断）-> out/q4b.txt"""
from pathlib import Path
exec((Path(__file__).with_name('q4.py')).read_text().split("for n in CK:")[0])
def block(net,enc_from,dec):   # enc_from: 触覚を見てよいトークン（0潜在,1関節トルク,'img'）。dec: デコーダーが触覚トークンを直接見てよいか
    e,d=net.transformer.encoder,net.transformer.decoder; ef,df=e.forward,d.forward
    def E_(src,mask=None,**k): m=torch.zeros(len(src),len(src),dtype=torch.bool,device=src.device); m[:,2]=True; m[2,2]=False; [m.__setitem__((slice(3,None) if i=='img' else i,2),False) for i in enc_from]; return ef(src,mask=m,**k)
    def D_(tgt,mem,**k): m=torch.zeros(len(tgt),len(mem),dtype=torch.bool,device=tgt.device); m[:,2]=not dec; return df(tgt,mem,**dict(k,memory_mask=m))
    e.forward,d.forward=E_,D_; return ef,df
m=Mod('④')
for l,ef,dc in (('全部通す',(0,1,'img'),True),('混ざる経路だけ（直接は遮断）',(0,1,'img'),False),('直接だけ（混ざらない）',(),True),('画像へだけ混ざる+直接',('img',),True),('関節トルクへだけ+直接',(1,),True),('潜在へだけ+直接',(0,),True),('どちらも遮断',(),False)):
    o=block(m.m.model,ef,dc); show('④ '+l,m(S,I,C,ix)); m.m.model.transformer.encoder.forward,m.m.model.transformer.decoder.forward=o
(WY/'out/q4b.txt').write_text('\n'.join(out)+'\n')
