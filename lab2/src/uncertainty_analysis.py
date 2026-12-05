"""Paired question-cluster bootstrap for fixed trained QNLI classifiers."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

root=Path(__file__).resolve().parents[1]; c=root/'results'/'controlled'; lab1=root.parent/'lab1'
data=pd.read_csv(lab1/'data'/'qnli_test.csv'); gold=data.label.to_numpy(); labels=['entailment','not_entailment']
paths={'tfidf':c/'p100_seed42'/'tfidf'/'test_predictions.csv','pair':c/'p100_seed42'/'minilm'/'test_predictions.csv','question_only':c/'ablation'/'question_only'/'test_predictions.csv','sentence_only':c/'ablation'/'sentence_only'/'test_predictions.csv'}
preds={}
for name,path in paths.items():
    p=pd.read_csv(path)
    assert p.sample_id.tolist()==data.sample_id.tolist() and p.gold.tolist()==gold.tolist()
    preds[name]=p.prediction.to_numpy()
groups,unique=pd.factorize(data.text_a,sort=True); n=len(unique)
def counts(pred):
    target=(gold=='not_entailment').astype(int); guessed=(pred=='not_entailment').astype(int)
    return np.stack([np.bincount(groups,weights=((target==i)&(guessed==j)),minlength=n) for i in range(2) for j in range(2)],axis=1)
def macro(c):
    tn,fp,fn,tp=np.moveaxis(c,-1,0); f0=np.divide(2*tn,2*tn+fp+fn,out=np.zeros_like(tn,dtype=float),where=(2*tn+fp+fn)!=0); f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp,dtype=float),where=(2*tp+fp+fn)!=0); return (f0+f1)/2
N=2000; rng=np.random.default_rng(2026); counts_by_model={name:counts(p) for name,p in preds.items()}; boot={name:np.empty(N) for name in preds}
for i in range(N):
    indices=rng.integers(0,n,size=n)
    for name,cnt in counts_by_model.items():boot[name][i]=macro(cnt[indices].sum(axis=0))
result={'method':'paired nonparametric bootstrap over unique question clusters on fixed QNLI test; fitted models and training data fixed','bootstrap_seed':2026,'replicates':N,'question_clusters':n,'test_rows':len(data),'interpretation':'intervals quantify test-sample variability conditional on these trained models, not training or seed variability','models':{},'paired_differences':{}}
for name,p in preds.items():
    score=f1_score(gold,p,labels=labels,average='macro'); assert abs(score-macro(counts_by_model[name].sum(axis=0)))<1e-12
    result['models'][name]={'macro_f1':score,'bootstrap_95_percentile_ci':np.quantile(boot[name],[.025,.975]).tolist()}
for a,b in [('pair','tfidf'),('pair','question_only'),('pair','sentence_only')]:
    delta=boot[a]-boot[b]
    result['paired_differences'][a+'_minus_'+b]={'difference':result['models'][a]['macro_f1']-result['models'][b]['macro_f1'],'bootstrap_95_percentile_ci':np.quantile(delta,[.025,.975]).tolist(),'note':'exploratory interval; no multiple-testing adjustment'}
out=c/'bootstrap.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(result,ensure_ascii=False,indent=2))
