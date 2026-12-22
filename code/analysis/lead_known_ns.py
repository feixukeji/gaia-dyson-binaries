"""Known-answer check of the Dyson test: the 21 neutron-star companions of El-Badry et al. (2024, OJAp 7, 58, Table 1; masses from follow-up radial velocities) in the DR4 binary sample.
Compares our M2 with the published mass and lists the verdict on a complete sphere.  Input: argv[1] = manuscript.tex (arXiv:2405.00089).  Output: out/lead/known_ns.csv"""
import re, sys, numpy as np, pandas as pd
O='/path/to/out/'; W=O+'sonnet/dysonv2/'
rows=[]
for l in open(sys.argv[1]).read().splitlines()[180:215]:
    m=re.match(r'(J\d{4}[+-]\d{4}) & \$([\d.]+).*?& \$([\d.]+) \\pm ([\d.]+)\$ & \$([\d.]+) \\pm ([\d.]+)\$.*& (\d{17,19}) ',l)
    if m: rows.append(dict(name=m[1],P=float(m[2]),M1p=float(m[3]),M2p=float(m[5]),eM2p=float(m[6]),dr3=int(m[7])))
T=pd.DataFrame(rows); assert len(T)==21,len(T)
q=pd.read_parquet(W+'sol_dr4.parquet',columns=['source_id','dr3_source_id','period','nss_solution_type'],filters=[('dr3_source_id','in',T.dr3.tolist())])
r=pd.read_parquet(W+'res_dr4.parquet',columns=['source_id','ok','exc','clean','full','partial','classIII','tmin'],filters=[('source_id','in',q.source_id.tolist())])
Q=pd.read_parquet(W+'qs_dr4.parquet',columns=['source_id','M1','M2','M2_lo'],filters=[('source_id','in',q.source_id.tolist())])
M=T.merge(q,left_on='dr3',right_on='dr3_source_id',how='left').merge(Q,on='source_id',how='left').merge(r,on='source_id',how='left')
M.to_csv(O+'lead/known_ns.csv',index=False)
print(M[['name','P','period','nss_solution_type','M1p','M1','M2p','eM2p','M2','M2_lo','tmin','ok','exc','clean','full','partial','classIII']].round(3).to_string())
k=M.M2.notna(); x=M.M2[k]/M.M2p[k]; print('in DR4 solutions',M.source_id.nunique(),'in binary sample',k.sum(),'excluded',(M.exc==True).sum(),'classIII',(M.classIII==True).sum(),'M2 ratio median',x.median(),'p16-84',x.quantile([.16,.84]).values)
