import warnings; warnings.filterwarnings("ignore")
"""System-by-system comparison of the v2 analysis with the independent (Codex) implementation written from the paper text.
Inputs: out/sonnet/dysonv2/res_dr4.parquet, qs_dr4.parquet; out/codex/exec_dysonindep2/indep_dr4.parquet. Output: stdout -> out/lead/indep2_compare.txt"""
import pandas as pd, numpy as np
O='/path/to/out/'
g=['f95_%d'%t for t in (100,150,200,300,500,700,1000)]
a=pd.read_parquet(O+'sonnet/dysonv2/res_dr4.parquet',columns=['source_id','kind','M2','M2_lo','tmin','ok','exc','f_tmin','clean','full','partial','closed_roche']+g)
c=pd.read_parquet(O+'codex/exec_dysonindep2/indep_dr4.parquet',columns=['source_id','in_binary_sample','M2','M2_lo','T_min','excluded_every_allowed_T','clean_excess','cls','only_below_Tmin','f_max_T_min']+['f_max_%04dK'%t for t in (100,150,200,300,500,700,1000)])
c=c.rename(columns={'M2':'cM2','M2_lo':'cM2_lo'})
m=a.merge(c,on='source_id',how='outer',indicator=True)
A=m._merge.ne('right_only'); C=m.in_binary_sample.fillna(False).astype(bool)
print('binary sample: ours',A.sum(),'theirs',C.sum(),'both',(A&C).sum(),'only ours',(A&~C).sum(),'only theirs',(~A&C).sum())
def pr(name,x,y,sel=None):
    x=x.fillna(False).astype(bool); y=y.fillna(False).astype(bool)
    if sel is not None: x=x&sel; y=y&sel
    print(f'{name}: ours {x.sum()} theirs {y.sum()} both {(x&y).sum()} only ours {(x&~y).sum()} only theirs {(y&~x).sum()}')
B=A&C
for lab,s in (('all',None),('common sample',B)):
    print('--',lab)
    pr('excluded',m.exc,m.excluded_every_allowed_T,s); pr('clean',m.clean,m.clean_excess,s)
    pr('full',m.full,m.cls=='full',s); pr('partial',m.partial,m.cls=='partial',s)
    pr('full or partial',m.full.fillna(False).astype(bool)|m.partial.fillna(False).astype(bool),m.cls.isin(['full','partial']),s)
    pr('only below Tmin',m.closed_roche,m.only_below_Tmin,s)
q=m[B]
for x,y in (('M2','cM2'),('M2_lo','cM2_lo'),('tmin','T_min'),('f_tmin','f_max_T_min'))+tuple((f'f95_{t}','f_max_%04dK'%t) for t in (100,150,200,300,500,700,1000)):
    r=(q[y]/q[x]).replace([np.inf,-np.inf],np.nan).dropna(); print('ratio theirs/ours',x,'n',len(r),'16/50/84/1/99',np.round(np.percentile(r,[16,50,84,1,99]),4))
e1=q.exc.fillna(False).astype(bool); e2=q.excluded_every_allowed_T.fillna(False).astype(bool)
for lab,s in (('only ours',e1&~e2),('only theirs',e2&~e1)):
    d=q[s]; gg=d[[f'f95_{t}' for t in (300,500,1000)]+['f_max_0300K','f_max_0500K','f_max_1000K','f_tmin','f_max_T_min']]
    print(lab,len(d),d.kind.value_counts().to_dict(),'median',gg.median().round(3).to_dict())
