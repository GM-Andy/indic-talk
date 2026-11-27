# Red-team checks for the MultiTalk replication. Replace JUDGES_CSV and LIPS_CSV with the merged judges and lips CSV paths, run from the repo root.
import pandas as pd, numpy as np
j=pd.read_csv('JUDGES_CSV'); s=pd.read_csv('replication/mt_sample.csv'); L=pd.read_csv('LIPS_CSV')
for c in ('score','dist','pred_offset'): j[c]=pd.to_numeric(j[c],errors='coerce')
s=s.sort_values(['lang','rank']); v=j[j.judge=='timing'][['uid','face_rate','n_frames']]
s=s.merge(v,on='uid'); s=s[(s.face_rate>=.6)&(s.n_frames>=100)]; s=s[s.groupby('lang').cumcount()<s.n_target]
T=j[(j.pair=='true')&j.uid.isin(s.uid)].merge(s[['uid','youtube_id']],on='uid')
print('n_frames by lang (median):',s.groupby('lang').n_frames.median().loc[['en','ja','zh','hi']].to_dict())
print('videos per lang:',s.groupby('lang').youtube_id.nunique().loc[['en','ja','zh','hi']].to_dict())
sn=T[T.judge=='syncnet_v2']
for lg in ['en','ja','zh','hi']:
    g=sn[sn.lang==lg].pred_offset; print(lg,'offset hist',g.value_counts().sort_index().loc[-6:6].to_dict(),'median',g.median())
for lg in ['en','ja','zh','hi']:
    g=sn[sn.lang==lg].pred_offset
    print(lg,'acc|o|<=1',round((g.abs()<=1).mean(),3),'acc around global med -2 (|o+2|<=1)',round(((g+2).abs()<=1).mean(),3),'|o|<=3',round((g.abs()<=3).mean(),3), 'MAD',round((g-g.median()).abs().median(),2))
st=T[T.judge=='stable_syncnet']
for lg in ['en','ja']:
    g=st[st.lang==lg].pred_offset; print('stable',lg,'median',g.median(),'acc<=1',round((g.abs()<=1).mean(),3))
# intra-video: clips per video
cp=s.groupby(['lang','youtube_id']).size().groupby('lang').agg(['mean','max']).loc[['en','ja','zh','hi']]; print(cp)
# R1 adjusting for lip speed
z=sn.merge(L,on='uid'); z=z[z.lip_speed_mp>0]; z['ll']=np.log(z.lip_speed_mp)
import statsmodels.formula.api as smf
z['score_z']=(z.score-z.score.mean())/z.score.std()
m=smf.mixedlm('score_z ~ C(lang, Treatment("en")) + ll',z[z.lang.isin(['en','ja','zh','hi'])],groups=z[z.lang.isin(['en','ja','zh','hi'])].youtube_id).fit()
print(m.summary().tables[1])
m0=smf.mixedlm('score_z ~ C(lang, Treatment("en"))',z[z.lang.isin(['en','ja','zh','hi'])],groups=z[z.lang.isin(['en','ja','zh','hi'])].youtube_id).fit()
print(m0.params.round(2).to_dict())
print('----')
S=pd.read_csv('replication/mt_sample.csv')[['uid','start','end']]
d=sn.merge(S,on='uid'); d['frac']=(d.start*25)%1
d['dur']=d.end-d.start
print(d.groupby('lang').pred_offset.agg(['median','std']).loc[['en','ja','zh','hi']])
print('corr offset~start',d[['pred_offset','start']].corr().iloc[0,1].round(2), ' by lang:',{l:round(g.pred_offset.corr(g.start),2) for l,g in d.groupby('lang') if l in('en','ja','zh','hi')})
d['sb']=pd.qcut(d.start,4,labels=False,duplicates='drop'); print(d.groupby(['sb']).pred_offset.median().to_dict())
# does the p0 gap depend on shift: synchformer p0 vs syncnet offset
sy=T[T.judge=='synchformer'][['uid','score','lang']].merge(sn[['uid','pred_offset']],on='uid')
sy['shift']=sy.pred_offset.abs().clip(upper=4)
print(sy.groupby('shift').score.agg(['median','count']).round(3).to_dict())
for lg in ['en','ja']: print(lg, sy[sy.lang==lg].groupby('shift').score.median().round(3).to_dict())
