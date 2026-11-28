# LSE-C decomposition on TalkVid 577 r100: gap (en minus lang, English SD) and FR gap at the 10%-English point, raw and cohort z.
import pandas as pd, numpy as np, sys
from sklearn.metrics import roc_auc_score
l=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else 'results/tv577/lsec_scores_tv577.csv')
t=l[l.version=='r100']; rng=np.random.default_rng(0)
def m(df,col,L):
  en=df[df.lang=='en'][col]; x=df[df.lang==L][col]; th=en.quantile(.1)
  return [(en.mean()-x.mean())/en.std(), (x<th).mean()-(en<th).mean()]
for L in ['ja','ko','zh','hi']:
  for j in ['lsec_official','lsec_nopad','lsec_atzero','dist_atzero']:
    for col in ['raw','z']:
      s=t[(t.judge==j)&t.lang.isin(['en',L])]; e=m(s,col,L); G=dict(tuple(s.groupby('speaker_id'))); sp=list(G)
      bs=np.array([m(pd.concat([G[k] for k in rng.choice(sp,len(sp))]),col,L) for _ in range(400)]); lo,hi=np.percentile(bs,[2.5,97.5],0)
      a=l[(l.judge==j)&(l.lang==L)]; auc=roc_auc_score(a.version=='r100',a[col])
      print(f"{L} {j:14s} {col:3s} gap {e[0]:.2f}[{lo[0]:.2f},{hi[0]:.2f}] FRgap {e[1]*100:+.0f}[{lo[1]*100:+.0f},{hi[1]*100:+.0f}] AUC {auc:.3f}")
