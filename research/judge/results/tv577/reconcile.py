# Reconcile LSE-C vs at-zero vs PJ gap on TalkVid 577. Needs the decision-judge clips CSV (branch claude/project-thread-3gfs8p) at /tmp/claude-0/dj/.
import pandas as pd, numpy as np
c=pd.read_csv('research/judge/results/tv577/combined_r100.csv')
t=c[c.version=='r100']
w=t.pivot_table(index=['uid','lang','speaker_id'],columns='judge',values='z').reset_index()
wr=t.pivot_table(index='uid',columns='judge',values='raw').add_suffix('_raw').reset_index()
w=w.merge(wr,on='uid')
d=pd.read_csv('/tmp/claude-0/dj/clips_syncnet_sr1_r100_both_en.csv'); d=d[d.pair=='true'][['uid','lse','z_end']]
d.columns=['uid','dj_lse','dj_z']
w=w.merge(d,on='uid'); pj=[x for x in w.columns if x.startswith('pjG_P_s') and not x.endswith('raw')]
w['pjG_mean']=w[pj].mean(axis=1)
print(len(w), sorted(c.judge.unique()))
lsecol=['LSE-C_syncnet_v2']
cols={'LSE-C official':'LSE-C_syncnet_v2_raw','DJ lse (cached emb)':'dj_lse','DJ Z (cohort)':'dj_z',
 'emb at-zero raw':'syncnet_emb_raw','emb at-zero z':'syncnet_emb','PJ-G mean z':'pjG_mean'}
print(w[[cols['LSE-C official'],'dj_lse']].corr())
spk=w.speaker_id.unique(); rng=np.random.default_rng(0)
def m(df,col):
  en=df[df.lang=='en'][col]; ja=df[df.lang=='ja'][col]
  gap=(en.mean()-ja.mean())/en.std()
  out=[gap]
  for q in (0.10,0.06):  # 10% en FR; ~LSE>=3 point (6% en FR)
    th=en.quantile(q); out.append((ja<th).mean()-(en<th).mean())
  return out
for k,col in cols.items():
  est=m(w,col); bs=[]
  g=dict(tuple(w.groupby('speaker_id')))
  for b in range(500):
    s=rng.choice(spk,len(spk)); bs.append(m(pd.concat([g[x] for x in s]),col))
  bs=np.array(bs); lo,hi=np.percentile(bs,[2.5,97.5],0)
  print(f"{k:22s} gap {est[0]:.2f}[{lo[0]:.2f},{hi[0]:.2f}]  frr10 ja-en {est[1]*100:+.0f}[{lo[1]*100:+.0f},{hi[1]*100:+.0f}]  frr6 ja-en {est[2]*100:+.0f}[{lo[2]*100:+.0f},{hi[2]*100:+.0f}]")
