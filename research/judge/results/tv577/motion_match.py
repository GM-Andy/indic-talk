import pandas as pd, numpy as np
c=pd.read_csv('research/judge/results/tv577/combined_r100.csv')
d=pd.read_csv('/tmp/claude-0/dj/window_decomp_r100.csv')[['uid','lip','vmotion']]
t=c[c.version=='r100'].pivot_table(index=['uid','lang','speaker_id'],columns='judge',values='raw').reset_index().merge(d,on='uid')
z=c[c.version=='r100'].pivot_table(index='uid',columns='judge',values='z').add_suffix('_z').reset_index(); t=t.merge(z,on='uid')
t['pj']=t[['pjG_P_s0_z','pjG_P_s1_z','pjG_P_s2_z']].mean(axis=1)
# coarsened exact matching on vmotion and lip quintiles (pooled), weights to the ja distribution
for L in ['ja','ko','zh']:
  s=t[t.lang.isin(['en',L])].copy()
  s['b']=pd.qcut(s.vmotion,5,labels=False).astype(str)+'_'+pd.qcut(s.lip,3,labels=False).astype(str)
  out=[]
  for col in ['LSE-C_syncnet_v2','syncnet_emb','pj','stable_syncnet']:
    en_sd=s[s.lang=='en'][col].std()
    def est(s):
      g=s.groupby(['b','lang'])[col].mean().unstack(); n=s[s.lang==L].groupby('b').size()
      g=g.dropna(); w=n.reindex(g.index).fillna(0)
      return ((g['en']-g[L])*w).sum()/w.sum()/en_sd
    raw=(s[s.lang=='en'][col].mean()-s[s.lang==L][col].mean())/en_sd
    rng=np.random.default_rng(0); spk=s.speaker_id.unique(); G=dict(tuple(s.groupby('speaker_id'))); bs=[]
    for _ in range(400):
      bs.append(est(pd.concat([G[x] for x in rng.choice(spk,len(spk))])))
    lo,hi=np.nanpercentile(bs,[2.5,97.5]); out.append(f"{col}: raw {raw:.2f} matched {est(s):.2f}[{lo:.2f},{hi:.2f}]")
  print(L,' | '.join(out))
