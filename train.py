import argparse,time,json
from pathlib import Path
import pandas as pd,numpy as np,joblib
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,f1_score
from xgboost import XGBClassifier
LABELS=['negative','neutral','positive']; IDS={'bert':'google-bert/bert-base-uncased','roberta':'FacebookAI/roberta-base','muril':'google/muril-base-cased','mbert':'google-bert/bert-base-multilingual-cased','banglabert':'csebuetnlp/banglabert','xlmr':'FacebookAI/xlm-roberta-base'}
def features(d): return (d.aspect+' [ASPECT] '+d.text).tolist()
def main():
 p=argparse.ArgumentParser(); p.add_argument('--model',required=True,choices=['classical','all','lr','svm','rf','xgb',*IDS]); p.add_argument('--batch',type=int,default=2); p.add_argument('--epochs',type=int,default=3); p.add_argument('--length',type=int,default=128); a=p.parse_args()
 tr,va,te=[pd.read_csv('data/'+s+'.csv') for s in ['train','validation','test']]; y=[d.label.map(LABELS.index).tolist() for d in [tr,va,te]]; out=Path('results'); out.mkdir(exist_ok=True)
 classical={'lr':LogisticRegression(max_iter=1500,class_weight='balanced'),'svm':LinearSVC(class_weight='balanced'),'rf':RandomForestClassifier(n_estimators=200,random_state=42,class_weight='balanced',n_jobs=-1),'xgb':XGBClassifier(n_estimators=150,max_depth=5,random_state=42,n_jobs=4,tree_method='hist')}
 names=list(classical) if a.model=='classical' else list(classical)+list(IDS)[:4] if a.model=='all' else [a.model]
 for name in names:
  dest=out/name; dest.mkdir(exist_ok=True); start=time.perf_counter()
  if name in classical:
   model=make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(2,5),max_features=50000,sublinear_tf=True),classical[name]); model.fit(features(tr),y[0]); joblib.dump(model,dest/'model.joblib'); elapsed=time.perf_counter()-start; start=time.perf_counter(); pred=model.predict(features(te))
  else:
   import torch
   from transformers import AutoTokenizer,AutoModelForSequenceClassification,Trainer,TrainingArguments,DataCollatorWithPadding,set_seed
   set_seed(42); tok=AutoTokenizer.from_pretrained(IDS[name]); model=AutoModelForSequenceClassification.from_pretrained(IDS[name],num_labels=3,id2label=dict(enumerate(LABELS)),label2id={v:k for k,v in enumerate(LABELS)})
   class DS(torch.utils.data.Dataset):
    def __init__(self,d,labels): self.enc=tok(d.text.tolist(),d.aspect.tolist(),truncation=True,max_length=a.length); self.labels=labels
    def __len__(self): return len(self.labels)
    def __getitem__(self,i): return {**{k:v[i] for k,v in self.enc.items()},'labels':self.labels[i]}
   ds=[DS(d,l) for d,l in zip([tr,va,te],y)]; args=TrainingArguments(output_dir=str(dest/'checkpoints'),num_train_epochs=a.epochs,per_device_train_batch_size=a.batch,per_device_eval_batch_size=a.batch,gradient_accumulation_steps=4,learning_rate=2e-5,eval_strategy='epoch',save_strategy='epoch',load_best_model_at_end=True,metric_for_best_model='macro_f1',save_total_limit=1,report_to='none',seed=42,dataloader_pin_memory=False)
   trainer=Trainer(model=model,args=args,train_dataset=ds[0],eval_dataset=ds[1],data_collator=DataCollatorWithPadding(tok),compute_metrics=lambda p:{'macro_f1':f1_score(p.label_ids,np.argmax(p.predictions,axis=1),average='macro')}); trainer.train(); trainer.save_model(str(dest/'model')); tok.save_pretrained(str(dest/'model')); elapsed=time.perf_counter()-start; start=time.perf_counter(); pred=trainer.predict(ds[2]).predictions.argmax(axis=1)
  infer=time.perf_counter()-start; report=classification_report(y[2],pred,labels=[0,1,2],target_names=LABELS,output_dict=True,zero_division=0); metrics={'model':name,'accuracy':accuracy_score(y[2],pred),'macro_f1':report['macro avg']['f1-score'],'macro_precision':report['macro avg']['precision'],'macro_recall':report['macro avg']['recall'],'weighted_f1':report['weighted avg']['f1-score'],'training_seconds':elapsed,'test_seconds':infer,'test_count':len(te),'confusion_matrix':confusion_matrix(y[2],pred,labels=[0,1,2]).tolist(),'report':report}; (dest/'metrics.json').write_text(json.dumps(metrics,indent=2)); te.assign(prediction=[LABELS[i] for i in pred]).to_csv(dest/'predictions.csv',index=False); print(name,metrics['macro_f1'])
if __name__=='__main__': main()
