# PJ kill gate (review, 28 Nov): offset-searched PJ vs offset-searched SyncNet-emb. Pooled FRR at 1% FAR (real swaps), ja gap, AUC.
import pandas as pd, numpy as np, sys
from sklearn.metrics import roc_auc_score
f=sys.argv[1]; neg=sys.argv[2] if len(sys.argv)>2 else 'swap'
d=pd.read_csv(f); d=d[d.audio_shift==0]
w=d.pivot_table(index=['uid','lang','speaker_id','version'],columns='judge',values='z').reset_index()
w['pjG_mean']=w[['pjG_P_s0','pjG_P_s1','pjG_P_s2']].mean(axis=1)
pos=w[w.version=='r100']; ng=w[w.version==neg]; rng=np.random.default_rng(0)
def met(P,N,j):
  th=np.quantile(N[j].dropna(),0.99); frr=(P[j]<=th).mean()
  en=P[P.lang=='en'][j]; ja=P[P.lang=='ja'][j]
  return frr,(en.mean()-ja.mean())/en.std(),(ja<=th).mean()-(en<=th).mean()
sp=pos.speaker_id.unique()
for j in ['syncnet_emb','pjG_mean','pjG_P_s0','pjG_P_s1','pjG_P_s2','pjG_enja']:
  e=met(pos,ng,j); Gp=dict(tuple(pos.groupby('speaker_id'))); Gn=dict(tuple(ng.groupby('speaker_id'))); bs=[]
  for _ in range(400):
    s=rng.choice(sp,len(sp)); bs.append(met(pd.concat([Gp[k] for k in s if k in Gp]),pd.concat([Gn[k] for k in s if k in Gn]),j))
  lo,hi=np.percentile(bs,[2.5,97.5],0)
  y=np.r_[np.ones(len(pos)),np.zeros(len(ng))]; auc=roc_auc_score(y,np.r_[pos[j].fillna(-9),ng[j].fillna(-9)])
  print(f"{j:12s} pooledFRR@1%FA {e[0]*100:.1f}[{lo[0]*100:.1f},{hi[0]*100:.1f}]  ja gap {e[1]:.2f}[{lo[1]:.2f},{hi[1]:.2f}]  ja-en FRR {e[2]*100:+.1f}[{lo[2]*100:+.1f},{hi[2]*100:+.1f}]  AUC {auc:.3f}")
