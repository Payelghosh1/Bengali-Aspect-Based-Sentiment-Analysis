import argparse,json,ast
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
p=argparse.ArgumentParser(); p.add_argument('file'); p.add_argument('--text',default='text'); p.add_argument('--aspect',default='aspect'); p.add_argument('--sentiment',default='sentiment'); p.add_argument('--nested',action='store_true',help='Aspect column contains list of dictionaries; use --aspect-key and --label-key'); p.add_argument('--aspect-key',default='aspect'); p.add_argument('--label-key',default='sentiment'); p.add_argument('--inspect',action='store_true'); a=p.parse_args()
f=Path(a.file)
if f.suffix=='.csv': d=pd.read_csv(f)
elif f.suffix=='.jsonl': d=pd.read_json(f,lines=True)
else: d=pd.read_json(f)
print(d.shape, d.columns.tolist()); print(d.head(3).to_string())
if a.inspect: raise SystemExit()
rows=[]
for _,r in d.iterrows():
 if pd.isna(r[a.text]): continue
 if a.nested:
  items=r[a.aspect]
  if isinstance(items,str):
   try: items=json.loads(items)
   except ValueError: items=ast.literal_eval(items)
  if not isinstance(items,list): raise ValueError('Expected list of aspect dictionaries')
  pairs=[(i[a.aspect_key],i[a.label_key]) for i in items]
 else: pairs=[(r[a.aspect],r[a.sentiment])]
 for aspect,label in pairs:
  if pd.isna(aspect) or pd.isna(label): continue
  rows.append((str(r[a.text]).strip(),str(aspect).strip(),str(label).strip().lower()))
d=pd.DataFrame(rows,columns=['text','aspect','label']); d=d[(d.text!='')&(d.aspect!='')].drop_duplicates(); mapping={'positive':'positive','negative':'negative','neutral':'neutral','pos':'positive','neg':'negative','neu':'neutral'}
if not set(d.label)<=set(mapping): raise ValueError(f'Unknown labels: {set(d.label)-set(mapping)}; map using dataset documentation, never guess numeric labels')
d.label=d.label.map(mapping); conflicts=d.groupby(['text','aspect']).label.transform('nunique')>1; print('Conflicting rows excluded:',conflicts.sum()); d=d[~conflicts].reset_index(drop=True)
groups=d.text.str.replace(r'\s+',' ',regex=True).str.strip(); tr,rest=next(GroupShuffleSplit(n_splits=1,test_size=.3,random_state=42).split(d,groups=groups)); v,t=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=42).split(d.iloc[rest],groups=groups.iloc[rest])); Path('data').mkdir(exist_ok=True)
for name,idx in [('train',tr),('validation',rest[v]),('test',rest[t])]:
 part=d.iloc[idx]; print(name,part.label.value_counts().to_dict()); assert part.label.nunique()==3, 'All splits must contain all classes'; part.to_csv('data/'+name+'.csv',index=False)
