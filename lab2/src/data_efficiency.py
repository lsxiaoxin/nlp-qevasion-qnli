"""QNLI learning curve: full official training pool, fixed Lab 1 held-out splits."""
from pathlib import Path
import argparse
import json
import os
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LAB1 = ROOT.parent / 'lab1'
sys.path.insert(0, str(LAB1 / '.deps'))
os.environ.setdefault('HF_HOME', str(LAB1 / 'cache' / 'huggingface'))
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datasets import load_dataset, DownloadConfig
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

REVISION='bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c'
LABELS=['entailment','not_entailment']
OUT=ROOT/'results'
def dump(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def pairs(df): return (df.text_a.fillna('').astype(str)+' [SEP] '+df.text_b.fillna('').astype(str)).tolist()

def run(args):
    random.seed(42); np.random.seed(42); OUT.mkdir(parents=True,exist_ok=True)
    start=time.time()
    ds=load_dataset('nyu-mll/glue','qnli',split='train',revision=REVISION,download_config=DownloadConfig(local_files_only=args.offline))
    train=ds.to_pandas().rename(columns={'question':'text_a','sentence':'text_b'})
    train['label']=train['label'].map({0:'entailment',1:'not_entailment'})
    if train[['text_a','text_b','label']].isna().any().any(): raise ValueError('Missing training fields; inspect before filtering')
    train['sample_id']='qnli_train-'+train.index.astype(str)
    val=pd.read_csv(LAB1/'data'/'qnli_validation.csv')
    test=pd.read_csv(LAB1/'data'/'qnli_test.csv')
    original_rows=len(train)
    excluded=train.text_a.isin(set(val.text_a)|set(test.text_a))
    excluded_ids=train.loc[excluded,['sample_id','idx']].to_dict('records')
    train=train.loc[~excluded].reset_index(drop=True)
    for a,b in [(train,val),(train,test),(val,test)]:
        overlap=set(a.text_a)&set(b.text_a)
        if overlap: raise ValueError(f'{len(overlap)} shared questions across partitions')
    print('Official train:',len(train),'validation:',len(val),'test:',len(test),flush=True)
    max_n=len(train); n10=round(.1*max_n); n30=round(.3*max_n)
    X=pairs(train); y=train.label.to_numpy(); xv=pairs(val); xt=pairs(test)
    runs=[]; manifests=[]
    def experiment(fraction, seed, ids):
        name=f'p{int(fraction*100):03d}_seed{seed}'
        dest=OUT/name; dest.mkdir(exist_ok=True)
        print('Starting',name,'samples',len(ids),flush=True)
        t=time.time()
        model=make_pipeline(TfidfVectorizer(ngram_range=(1,1),max_features=60000,sublinear_tf=True),LogisticRegression(max_iter=1000,random_state=42,class_weight='balanced'))
        model.fit([X[i] for i in ids],y[ids]); elapsed=time.time()-t
        records={}
        for split,data,features in [('validation',val,xv),('test',test,xt)]:
            pred=model.predict(features); prob=model.predict_proba(features)
            report={'accuracy':accuracy_score(data.label,pred),'macro_f1':f1_score(data.label,pred,labels=LABELS,average='macro',zero_division=0),'per_class':classification_report(data.label,pred,labels=LABELS,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(data.label,pred,labels=LABELS).tolist()}
            dump(dest/(split+'_metrics.json'),report)
            result=pd.DataFrame({'sample_id':data.sample_id,'gold':data.label,'prediction':pred})
            for i,label in enumerate(model.classes_): result['probability_'+label]=prob[:,i]
            result.to_csv(dest/(split+'_predictions.csv'),index=False,encoding='utf-8-sig')
            records[split]=report
        chosen=train.iloc[ids][['sample_id','idx','label']]
        chosen.to_csv(dest/'train_ids.csv',index=False,encoding='utf-8-sig')
        row={'fraction':fraction,'seed':seed,'train_rows':len(ids),'train_entailment':int((y[ids]=='entailment').sum()),'train_not_entailment':int((y[ids]=='not_entailment').sum()),'accuracy':records['test']['accuracy'],'macro_f1':records['test']['macro_f1'],'validation_macro_f1':records['validation']['macro_f1'],'fit_seconds':elapsed}
        runs.append(row); manifests.append({'run':name,'train_ids_file':str((dest/'train_ids.csv').relative_to(ROOT)),'subset_size':len(ids)})
        print(name,'accuracy',f"{row['accuracy']:.4f}",'macro F1',f"{row['macro_f1']:.4f}",'fit seconds',f'{elapsed:.1f}',flush=True)
    for seed in args.seeds:
        ids30,_=train_test_split(np.arange(max_n),train_size=n30,stratify=y,random_state=seed)
        ids10,_=train_test_split(ids30,train_size=n10,stratify=y[ids30],random_state=seed+1000)
        assert set(ids10)<=set(ids30)
        for fraction,ids in [(0.1,ids10),(0.3,ids30)]: experiment(fraction,seed,ids)
    # The full dataset is identical across subset seeds and the estimator is fixed.
    experiment(1.0,42,np.arange(max_n))
    df=pd.DataFrame(runs); df.to_csv(OUT/'runs.csv',index=False,encoding='utf-8-sig')
    agg=df.groupby('fraction').agg(n=('macro_f1','size'),train_rows=('train_rows','first'),accuracy_mean=('accuracy','mean'),accuracy_std=('accuracy','std'),macro_f1_mean=('macro_f1','mean'),macro_f1_std=('macro_f1','std'),fit_seconds_mean=('fit_seconds','mean')).reset_index()
    agg.to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(7,4)); ax.errorbar(agg.fraction*100,agg.macro_f1_mean,yerr=agg.macro_f1_std.fillna(0),marker='o',capsize=4,color='#386ea4'); ax.set_xticks([10,30,100]); ax.set(xlabel='Fraction of official QNLI train (%)',ylabel='Test Macro-F1',title='QNLI training-data efficiency'); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(OUT/'learning_curve.png',dpi=180); plt.close(fig)
    dump(OUT/'experiment_config.json',{'dataset':'nyu-mll/glue:qnli','revision':REVISION,'official_train_rows':original_rows,'excluded_overlapping_question_rows':len(excluded_ids),'excluded_ids':excluded_ids,'train_pool_size':max_n,'fractions':[0.1,0.3,1.0],'seeds':args.seeds,'sampling':'stratified, 10% nested in 30%; complete eligible training pool run once','validation_test':'Lab1 fixed question-disjoint splits; 2713 validation, 2750 test','model':'TF-IDF unigram max_features=60000 sublinear_tf + class-balanced LogisticRegression max_iter=1000','thread_limit':2,'total_seconds':time.time()-start,'test_metrics_note':'Descriptive evaluation for predefined data fractions, not used for hyperparameter selection','manifests':manifests})
    print('Complete. Total seconds',round(time.time()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]); p.add_argument('--offline',action='store_true',help='use a previously downloaded Hugging Face cache'); run(p.parse_args())
