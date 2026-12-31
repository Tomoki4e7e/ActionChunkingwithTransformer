"""問い3 -> out/q3.txt"""
from base import *
z=np.load(WY/'out/hold.npz'); S,I,C,run=z['S'],z['I'],z['C'],z['run']; rt=slice(36,126); out=[f'把持後の入力 {len(run)}（{len(set(run))}試行）。値=元の移動の向きに残る割合']
G={'画像':'I','右の幅':[16],'右のトルク':list(range(27,36)),'右腕の関節':list(range(9,16)),'右の触覚':'C','左の全部':list(range(0,8))+list(range(18,27)),'触覚以外の右+画像':'X','全部':'*'}
for n in CK:
    m=Mod(n); d=lambda p:pos(p[:,19,RA])-pos(p[:,0,RA]); base=d(m(S[:,0],I[:,0],C[:,0])); nb=np.linalg.norm(base,axis=1); out.append(f'{n}: 元の移動 {nb.mean():.0f} mm')
    for j,src in ((1,'A 閉じる前'),(2,'B 空振り試行')):
        o=[]
        for g,ch in G.items():
            s,i,c=S[:,0].astype(np.float64).copy(),I[:,0],C[:,0].copy()
            if ch in('I','X','*'): i=I[:,j]
            if ch in('C','*'): s[:,rt]+=C[:,j][:,1]-c[:,1]; c[:,1]=C[:,j][:,1]
            if isinstance(ch,list): s[:,ch]=S[:,j][:,ch]
            if ch in('X','*'): k=[16,*range(27,36),*range(9,16)]; s[:,k]=S[:,j][:,k]
            if ch=='*': s,c,i=S[:,j],C[:,j],I[:,j]
            v=(d(m(s,i,c))*base).sum(1)/nb**2; o.append(f'{g} {ci(v,run)}')
        out.append(f'   {src}: '+' | '.join(o))
    del m
(WY/'out/q3.txt').write_text('\n'.join(out)+'\n'); print('\n'.join(out))
