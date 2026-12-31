"""送信済みの記録の行数・最後のエポック・ファイル名を確認する"""
import wandb
a=wandb.Api(timeout=30)
for i in ('a617ifco','zc3uj7qp'):
    r=a.run('prometheus4e7e0811-waseda-university/act_sock_v4/'+i); e=[int(x) for x in r.history(samples=20000,keys=['epoch']).epoch]; print(r.name,r.group,r.state,'行',len(e),'重複',len(e)-len(set(e)),'最後',max(e,default=None),r.url,[f.name for f in r.files()],{k:r.config.get(k) for k in ('arm_touch','arm_touch_pcs','arm_touch_jitter_sd','lr','seed')})
