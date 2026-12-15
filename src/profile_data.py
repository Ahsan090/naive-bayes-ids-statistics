import sys, pandas as pd, numpy as np
d=pd.read_csv(sys.argv[1]);d.columns=d.columns.str.strip()
print(d.shape);print(d.Label.value_counts())
x=d.drop(columns='Label')
print('inf',int(np.isinf(x).sum().sum()),'nan',int(x.isna().sum().sum()))
n=(x<0).sum(); print('neg',n[n>0].to_dict())
print('dups',int(d.duplicated().sum()),'const',list(x.columns[x.nunique()<=1]))
print([c for c in x.columns])
