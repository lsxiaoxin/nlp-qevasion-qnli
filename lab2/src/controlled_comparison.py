"""CPU-friendly paired learning curves and input ablation on Lab 1 QNLI data.

Two representations see identical sampled examples; sentence embeddings are
the fingerprint-verified cached representations produced by Lab 1.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import time

os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

ROOT=Path(__file__).resolve().parents[1]
LAB1=ROOT.parent/'lab1'
OUT=ROOT/'results'/'controlled'
LABELS=['entailment','not_entailment']
SEEDS=[11,22,33]

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')

def pairs(df): return (df.text_a.fillna('').astype(str)+' [SEP] '+df.text_b.fillna('').astype(str)).tolist()

def embeddings(df,split,config):
    arrays=[]
    for col in ['text_a','text_b']:
        path=LAB1/'results'/'models'/f'qnli_{split}_{col}.npy'
        metadata=path.with_suffix('.json')
        vals=df[col].fillna('').astype(str).tolist()
        expected=hashlib.sha256(json.dumps([config['model'],config['model_revision'],config['max_length'],vals],ensure_ascii=False).encode()).hexdigest()
        if not path.exists() or not metadata.exists(): raise FileNotFoundError(f'Missing Lab 1 embedding cache: {path}; rerun Lab 1 first')
        if json.loads(metadata.read_text(encoding='utf8'))['sha256']!=expected: raise ValueError(f'Embedding/text fingerprint mismatch: {path}')
        arr=np.load(path)
        if arr.ndim!=2 or len(arr)!=len(df) or not np.isfinite(arr).all(): raise ValueError(f'Invalid cache: {path}')
        arrays.append(arr)
    return arrays

def concat(a,b): return np.concatenate([a,b,np.abs(a-b),a*b],axis=1)

def fit_eval(model, xtrain, ytrain, inputs, frames, run_dir):
    t=time.perf_counter(); model.fit(xtrain,ytrain); train_sec=time.perf_counter()-t
    metrics={}
    for split in ['validation','test']:
        frame=frames[split]; t=time.perf_counter(); pred=model.predict(inputs[split]); predict_sec=time.perf_counter()-t
        proba=model.predict_proba(inputs[split]); classes=list(model.classes_)
        result={'accuracy':accuracy_score(frame.label,pred),'macro_f1':f1_score(frame.label,pred,labels=LABELS,average='macro',zero_division=0),'classification_report':classification_report(frame.label,pred,labels=LABELS,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(frame.label,pred,labels=LABELS).tolist(),'prediction_seconds':predict_sec}
        save(run_dir/f'{split}_metrics.json',result)
        rows=pd.DataFrame({'sample_id':frame.sample_id,'gold':frame.label,'prediction':pred})
        for i,c in enumerate(classes):rows['probability_'+c]=proba[:,i]
        rows.to_csv(run_dir/f'{split}_predictions.csv',index=False,encoding='utf-8-sig')
        metrics[split]=result
    return metrics,train_sec

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    random.seed(42);np.random.seed(42)
    frames={s:pd.read_csv(LAB1/'data'/f'qnli_{s}.csv') for s in ['train','validation','test']}
    if len(frames['train'])!=6000: raise ValueError('Expected the 6000-example Lab 1 training pool')
    for x,y in [('train','validation'),('train','test'),('validation','test')]:
        if set(frames[x].text_a)&set(frames[y].text_a):raise ValueError(f'Question overlap: {x}/{y}')
    config=json.loads((LAB1/'results'/'run_config.json').read_text(encoding='utf8'))
    embeddings_by_split={s:embeddings(frames[s],s,config) for s in frames}
    features={s:concat(*embeddings_by_split[s]) for s in frames}
    text={s:pairs(df) for s,df in frames.items()}
    y=frames['train'].label.to_numpy(); pool=np.arange(len(y)); records=[]
    splits=[]
    for seed in SEEDS:
        m,_=train_test_split(pool,train_size=1800,stratify=y,random_state=seed)
        small,_=train_test_split(m,train_size=600,stratify=y[m],random_state=seed+1000)
        assert set(small)<=set(m)
        splits.extend([(10,seed,small),(30,seed,m)])
    splits.append((100,42,pool))
    for fraction,seed,idx in splits:
        outdir=OUT/f'p{fraction:03}_seed{seed}';outdir.mkdir(parents=True,exist_ok=True)
        frames['train'].iloc[idx][['sample_id','label']].to_csv(outdir/'train_ids.csv',index=False,encoding='utf-8-sig')
        for name in ['tfidf','minilm']:
            if name=='tfidf':
                model=make_pipeline(TfidfVectorizer(ngram_range=(1,1),max_features=60000,sublinear_tf=True),LogisticRegression(max_iter=1000,random_state=42,class_weight='balanced'))
                train_x=[text['train'][i] for i in idx]; inputs={s:text[s] for s in ['validation','test']}
            else:
                model=LogisticRegression(max_iter=1000,random_state=42,class_weight='balanced')
                train_x=features['train'][idx]; inputs={s:features[s] for s in ['validation','test']}
            m,seconds=fit_eval(model,train_x,y[idx],inputs,frames,outdir/name)
            r={'fraction':fraction,'seed':seed,'train_rows':len(idx),'model':name,'validation_macro_f1':m['validation']['macro_f1'],'test_accuracy':m['test']['accuracy'],'test_macro_f1':m['test']['macro_f1'],'fit_seconds':seconds}
            records.append(r); print(f"{fraction}% seed={seed} {name} F1={r['test_macro_f1']:.4f} fit={seconds:.2f}s",flush=True)
    df=pd.DataFrame(records); df.to_csv(OUT/'runs.csv',index=False,encoding='utf-8-sig')
    summ=df.groupby(['model','fraction']).agg(n=('test_macro_f1','size'),train_rows=('train_rows','first'),accuracy_mean=('test_accuracy','mean'),accuracy_std=('test_accuracy','std'),f1_mean=('test_macro_f1','mean'),f1_std=('test_macro_f1','std'),fit_seconds_mean=('fit_seconds','mean')).reset_index()
    summ.to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
    pivot=df.pivot(index=['fraction','seed'],columns='model',values='test_macro_f1').reset_index(); pivot['minilm_minus_tfidf']=pivot.minilm-pivot.tfidf
    pivot.to_csv(OUT/'paired_differences.csv',index=False,encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(7,4))
    for model,group in summ.groupby('model'):
        ax.errorbar(group.fraction,group.f1_mean,yerr=group.f1_std.fillna(0),marker='o',capsize=4,label={'tfidf':'TF-IDF + LR','minilm':'MiniLM + LR'}[model])
    ax.set(xlabel='Fraction of fixed 6000-example pool (%)',ylabel='Test Macro-F1',title='Controlled learning curves on QNLI');ax.set_xticks([10,30,100]);ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(OUT/'paired_learning_curves.png',dpi=180);plt.close(fig)
    # Input ablation uses identical fixed 6000 examples; no model or threshold selection on test.
    ablation=[]
    for mode in ['question_only','sentence_only','pair']:
        features_mode={s:(a if mode=='question_only' else b if mode=='sentence_only' else concat(a,b)) for s,(a,b) in embeddings_by_split.items()}
        model=LogisticRegression(max_iter=1000,random_state=42,class_weight='balanced')
        m,sec=fit_eval(model,features_mode['train'],y,{s:features_mode[s] for s in ['validation','test']},frames,OUT/'ablation'/mode)
        ablation.append({'input':mode,'train_rows':len(y),'validation_macro_f1':m['validation']['macro_f1'],'test_accuracy':m['test']['accuracy'],'test_macro_f1':m['test']['macro_f1'],'fit_seconds':sec})
        print('ablation',mode,'F1',f"{m['test']['macro_f1']:.4f}",flush=True)
    pd.DataFrame(ablation).to_csv(OUT/'ablation.csv',index=False,encoding='utf-8-sig')
    save(OUT/'config.json',{'train_pool':'Lab 1 fixed QNLI train, 6000 examples','fractions':[10,30,100],'seeds':SEEDS,'100_percent_runs':1,'sample_rule':'stratified; 10% subset of 30% for each seed','evaluation':'unchanged Lab 1 validation/test','representation':'MiniLM fingerprint-verified cached unit vectors; concatenation [q,s,abs(q-s),q*s]','ablation':'question-only vs sentence-only vs pair, fixed 6000','timing_limit':'MiniLM fit times exclude encoder loading and preprocessing; not comparable as end-to-end CPU time','metric_usage':'exploratory comparison using the same test set after prior results had already been viewed; not an independent blind test'})
    print('Completed controlled comparison',flush=True)

if __name__=='__main__':main()
