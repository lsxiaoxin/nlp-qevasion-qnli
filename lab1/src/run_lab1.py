"""Reproducible QEvasion/QNLI baselines. Run from any working directory."""
import argparse
import hashlib
from datetime import datetime, timezone
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.deps'))
os.environ.setdefault('HF_HOME', str(ROOT / 'cache' / 'huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datasets import load_dataset
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import normalize
import joblib

SEED = 42
LABELS = ['Clear Reply', 'Ambivalent', 'Clear Non-Reply']
OUT = ROOT / 'results'
DATA = ROOT / 'data'

def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')

def get_data(args):
    print('Loading QEvasion and QNLI...', flush=True)
    qe = load_dataset('ailsntua/QEvasion', revision=args.qe_revision)
    qn = load_dataset('nyu-mll/glue', 'qnli', revision=args.qnli_revision)
    print('QEvasion splits:', {k: len(v) for k, v in qe.items()}, flush=True)
    print('QNLI splits:', {k: len(v) for k, v in qn.items()}, flush=True)
    save_json(OUT / 'data_metadata.json', {'loaded_at_utc':datetime.now(timezone.utc).isoformat(), 'qevasion_revision': args.qe_revision, 'qnli_revision': args.qnli_revision, 'qevasion_splits': {k: len(v) for k,v in qe.items()}, 'qnli_splits': {k: len(v) for k,v in qn.items()}, 'seed': SEED, 'qe_fields': {k: list(v.features) for k,v in qe.items()}, 'qnli_fields': {k: list(v.features) for k,v in qn.items()}})
    qtrain, qtest = qe['train'].to_pandas(), qe['test'].to_pandas()
    def adapt_qe(df, split):
        df = df.copy()
        df['label'] = df['clarity_label'].replace({'Ambivalent Reply':'Ambivalent'})
        df['text_a'], df['text_b'] = df['question'], df['interview_answer']
        df['group'] = df['url'].fillna('').astype(str).str.strip()
        df['split_original'] = split
        return df
    qtrain, qtest = adapt_qe(qtrain, 'train'), adapt_qe(qtest, 'test')
    def clean(df, name):
        original = len(df)
        valid = df['label'].notna() & df['text_a'].notna() & df['text_b'].notna() & df['text_a'].astype(str).str.strip().ne('') & df['text_b'].astype(str).str.strip().ne('')
        df = df[valid].copy().reset_index(drop=True)
        print(f'{name}: {original} -> {len(df)} (missing/empty text or label)', flush=True)
        df['sample_id'] = [f'{name}-{i}' for i in range(len(df))]
        return df
    qtrain, qtest = clean(qtrain, 'qe_train'), clean(qtest, 'qe_test')
    unknown = set(qtrain.label.unique()).union(qtest.label.unique()) - set(LABELS)
    if unknown: raise ValueError(f'Unknown QE labels: {unknown}')
    # Exclude official test interviews from the training pool before group splitting.
    missing = qtrain.group.eq('')
    qtrain.loc[missing, 'group'] = 'missing-' + qtrain.loc[missing, 'sample_id']
    overlap = set(qtrain.group) & set(qtest.group[qtest.group.ne('')])
    removed = int(qtrain.group.isin(overlap).sum())
    qtrain = qtrain.loc[~qtrain.group.isin(overlap)].copy()
    tr, val = next(GroupShuffleSplit(test_size=.2, n_splits=1, random_state=SEED).split(qtrain, groups=qtrain.group))
    qtr, qval = qtrain.iloc[tr].copy(), qtrain.iloc[val].copy()
    save_json(OUT / 'qe_leakage.json', {'original_train_test_shared_urls': len(overlap), 'excluded_train_rows': removed, 'shared_url_examples': sorted(overlap)[:10], 'train_test_shared_urls_after_exclusion': len(set(qtrain.group)&set(qtest.group[qtest.group.ne('')])), 'train_val_shared_urls': len(set(qtr.group)&set(qval.group)), 'qe_train_missing_url_count': int(missing.sum()), 'note': 'Training rows sharing an official test interview URL are excluded; internal validation is also grouped by URL.'})
    def adapt_qn(ds, name):
        df = ds.to_pandas().rename(columns={'question':'text_a','sentence':'text_b'})
        df['label'] = df['label'].map({0:'entailment',1:'not_entailment'})
        return clean(df, name)
    nt = adapt_qn(qn['train'], 'qnli_train')
    nv = adapt_qn(qn['validation'], 'qnli_validation')
    # Public QNLI test has no labels; do not put the same question in both subsets.
    a,b = next(GroupShuffleSplit(test_size=.5, n_splits=1, random_state=SEED).split(nv, groups=nv.text_a))
    nval, ntest = nv.iloc[a].copy(), nv.iloc[b].copy()
    if args.qnli_train_size and args.qnli_train_size < len(nt):
        ids,_ = train_test_split(np.arange(len(nt)), train_size=args.qnli_train_size, stratify=nt.label, random_state=SEED)
        nt = nt.iloc[ids].copy()
    splits = {'qe_train':qtr, 'qe_validation':qval, 'qe_test':qtest, 'qnli_train':nt, 'qnli_validation':nval, 'qnli_test':ntest}
    DATA.mkdir(exist_ok=True)
    for k,v in splits.items(): v.to_csv(DATA / (k+'.csv'), index=False, encoding='utf-8-sig')
    return splits

def load_local():
    return {x: pd.read_csv(DATA / (x+'.csv')) for x in ['qe_train','qe_validation','qe_test','qnli_train','qnli_validation','qnli_test']}

def eda(splits):
    stats = []
    for name,df in splits.items():
        a, b = df.text_a.fillna('').astype(str), df.text_b.fillna('').astype(str)
        stats.append({'split':name,'rows':len(df),'missing_text_a':int(a.str.strip().eq('').sum()),'missing_text_b':int(b.str.strip().eq('').sum()),'mean_question_words':float(a.str.split().str.len().mean()),'mean_answer_words':float(b.str.split().str.len().mean()),'duplicate_pairs':int(df.duplicated(['text_a','text_b']).sum()),'labels':df.label.value_counts().to_dict()})
    save_json(OUT/'statistics.json', stats)
    pd.DataFrame(stats).to_csv(OUT/'statistics.csv', index=False, encoding='utf-8-sig')
    df = splits['qe_train']
    fig, ax = plt.subplots(figsize=(8,4)); df.label.value_counts().plot.bar(ax=ax, color='#4677a8'); ax.set(title='QEvasion training: clarity labels',ylabel='Samples',xlabel='Label'); fig.tight_layout(); fig.savefig(OUT/'label_distribution.png',dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4));
    for label in LABELS:
        values = df.loc[df.label.eq(label),'text_b'].astype(str).str.split().str.len().clip(upper=1000)
        ax.hist(values, bins=35, alpha=.45, label=label)
    ax.set(title='QEvasion answer length by label',xlabel='Words (capped at 1000 for display)',ylabel='Samples'); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'answer_lengths.png',dpi=150); plt.close(fig)
    if 'evasion_label' in df:
        fig,ax=plt.subplots(figsize=(9,4)); df.evasion_label.fillna('(missing)').replace('', '(missing)').value_counts().plot.bar(ax=ax,color='#6d9e7c'); ax.set(title='QEvasion training: evasion labels',ylabel='Samples'); fig.tight_layout(); fig.savefig(OUT/'evasion_distribution.png',dpi=150); plt.close(fig)

def texts(df): return (df.text_a.fillna('').astype(str) + ' [SEP] ' + df.text_b.fillna('').astype(str)).tolist()

def evaluate(name, model, X, df, labels):
    pred = model.predict(X); proba = model.predict_proba(X)
    classes = list(model.classes_)
    p,r,f,_=precision_recall_fscore_support(df.label,pred,labels=labels,average='macro',zero_division=0)
    report = {'accuracy':accuracy_score(df.label,pred),'macro_precision':p,'macro_recall':r,'macro_f1':f,'classification_report':classification_report(df.label,pred,labels=labels,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(df.label,pred,labels=labels).tolist(),'labels':labels}
    dest=OUT/name; dest.mkdir(parents=True,exist_ok=True); save_json(dest/'metrics.json',report)
    cols=[c for c in ['sample_id','text_a','text_b','label','group','president','evasion_label'] if c in df]
    result=df[cols].copy().rename(columns={'label':'gold'}); result['prediction']=pred
    for i,c in enumerate(classes): result['probability_'+str(c)]=proba[:,i]
    result.to_csv(dest/'predictions.csv',index=False,encoding='utf-8-sig')
    cm=np.array(report['confusion_matrix']); fig,ax=plt.subplots(figsize=(6,5)); ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(len(labels)),labels,rotation=30,ha='right'); ax.set_yticks(range(len(labels)),labels); ax.set(xlabel='Predicted',ylabel='Gold',title=name)
    for i in range(len(labels)):
        for j in range(len(labels)): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.tight_layout(); fig.savefig(dest/'confusion_matrix.png',dpi=150); plt.close(fig)
    print(name, 'accuracy=',round(report['accuracy'],4),'macro_f1=',round(f,4),flush=True)
    return report

def run(args):
    start_run=time.time()
    random.seed(SEED); np.random.seed(SEED)
    OUT.mkdir(exist_ok=True); (OUT/'models').mkdir(exist_ok=True)
    import importlib.metadata as metadata
    save_json(OUT/'environment.json', {'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'packages':{x: metadata.version(x) for x in ['datasets','sentence-transformers','transformers','scikit-learn','pandas','numpy','torch','matplotlib']}})
    splits=load_local() if args.use_local else get_data(args)
    eda(splits)
    records=[]; models={}
    for task in ['qe','qnli']:
        train, val, test = [splits[task+'_'+s] for s in ['train','validation','test']]
        labels=LABELS if task=='qe' else ['entailment','not_entailment']
        for kind in ['majority','tfidf_unigram','tfidf_bigram']:
            model=DummyClassifier(strategy='most_frequent') if kind=='majority' else make_pipeline(TfidfVectorizer(ngram_range=(1,2 if kind=='tfidf_bigram' else 1),max_features=60000,sublinear_tf=True),LogisticRegression(max_iter=1000,random_state=SEED,class_weight='balanced'))
            start=time.time(); model.fit(texts(train),train.label); v=evaluate(task+'_'+kind+'_validation',model,texts(val),val,labels)
            records.append({'task':task,'model':kind,'validation_macro_f1':v['macro_f1'],'seconds':round(time.time()-start,2)}); models[(task,kind)]=model
        best=max(['tfidf_unigram','tfidf_bigram'],key=lambda k:next(x['validation_macro_f1'] for x in records if x['task']==task and x['model']==k))
        for kind in ['majority',best]:
            model=models[(task,kind)]; evaluate(task+'_'+kind+'_test',model,texts(test),test,labels); joblib.dump(model,OUT/'models'/f'{task}_{kind}.joblib')
        save_json(OUT/(task+'_selected.json'),{'best_tfidf':best,'selection':'validation macro F1'})
    # QNLI binary label equivalence is an explicit, weak proxy, not a ground-truth alignment.
    ntest=splits['qnli_test']; best=json.loads((OUT/'qe_selected.json').read_text(encoding='utf-8'))['best_tfidf']; source=models[('qe',best)]
    raw=source.predict(texts(ntest)); source_probs=source.predict_proba(texts(ntest)); reply_index=list(source.classes_).index('Clear Reply')
    p_reply=source_probs[:,reply_index]; mapped=np.where(p_reply>=.5,'entailment','not_entailment')
    m={'mapping':{'Clear Reply':'entailment','Ambivalent':'not_entailment','Clear Non-Reply':'not_entailment'},'interpretation':'Exploratory proxy only: answer clarity is not equivalent to sentence entailment. No QNLI training used. Sum the two non-reply proxy probabilities and choose the larger binary proxy.','accuracy':accuracy_score(ntest.label,mapped),'macro_f1':f1_score(ntest.label,mapped,average='macro'),'classification_report':classification_report(ntest.label,mapped,output_dict=True,zero_division=0)}
    save_json(OUT/'direct_transfer'/'metrics.json',m); pd.DataFrame({'sample_id':ntest.sample_id,'gold':ntest.label,'source_prediction':raw,'proxy_prediction':mapped,'probability_proxy_entailment':p_reply,'probability_proxy_not_entailment':1-p_reply}).to_csv(OUT/'direct_transfer'/'predictions.csv',index=False,encoding='utf-8-sig')
    if not args.skip_embeddings:
        import torch
        from sentence_transformers import SentenceTransformer
        torch.manual_seed(SEED); torch.set_num_threads(args.threads)
        encoder=SentenceTransformer(args.model,device='cpu', revision=args.model_revision); encoder.max_seq_length=args.max_length
        print('Encoding with',args.model,'max length',args.max_length,flush=True)
        for task in ['qe','qnli']:
            embed_start=time.time()
            frames=[splits[task+'_'+s] for s in ['train','validation','test']]
            features=[]
            for split,df in zip(['train','validation','test'],frames):
                # Separate sentence representations preserve the question even for long answers.
                arr=[]
                for col in ['text_a','text_b']:
                    path=OUT/'models'/f'{task}_{split}_{col}.npy'
                    vals=df[col].fillna('').astype(str).tolist()
                    key=hashlib.sha256(json.dumps([args.model,args.model_revision,args.max_length,vals],ensure_ascii=False).encode()).hexdigest()
                    meta=path.with_suffix('.json')
                    if path.exists() and meta.exists() and json.loads(meta.read_text())['sha256']==key: v=np.load(path)
                    else:
                        print('Encoding',task,split,col,len(vals),flush=True)
                        v=encoder.encode(vals,batch_size=args.batch_size,show_progress_bar=True,convert_to_numpy=True,normalize_embeddings=True)
                        np.save(path,v); save_json(meta,{'sha256':key})
                    arr.append(v)
                features.append(np.concatenate([arr[0],arr[1],np.abs(arr[0]-arr[1]),arr[0]*arr[1]],axis=1))
            train,val,test=frames; labels=LABELS if task=='qe' else ['entailment','not_entailment']
            clf=LogisticRegression(max_iter=1000,random_state=SEED,class_weight='balanced'); clf.fit(features[0],train.label)
            v=evaluate(task+'_sentence_transformer_validation',clf,features[1],val,labels); evaluate(task+'_sentence_transformer_test',clf,features[2],test,labels)
            joblib.dump(clf,OUT/'models'/f'{task}_sentence_transformer.joblib'); records.append({'task':task,'model':'sentence_transformer','validation_macro_f1':v['macro_f1'],'seconds':round(time.time()-embed_start,2)})
    save_json(OUT/'run_config.json',{**vars(args),'total_seconds':round(time.time()-start_run,2)}); pd.DataFrame(records).to_csv(OUT/'validation_comparison.csv',index=False,encoding='utf-8-sig')
    print('Done. Outputs:',OUT,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--qe-revision',default='3afc18f0b582b3cfdb927822cff57ddc6e871f9c'); p.add_argument('--qnli-revision',default='bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c'); p.add_argument('--qnli-train-size',type=int,default=6000); p.add_argument('--model',default='sentence-transformers/all-MiniLM-L6-v2'); p.add_argument('--model-revision',default='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'); p.add_argument('--max-length',type=int,default=256); p.add_argument('--batch-size',type=int,default=32); p.add_argument('--threads',type=int,default=4); p.add_argument('--use-local',action='store_true'); p.add_argument('--skip-embeddings',action='store_true'); run(p.parse_args())
