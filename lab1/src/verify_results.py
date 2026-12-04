"""Check split isolation and recompute saved test metrics from predictions."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

root=Path(__file__).resolve().parents[1]
data=root/'data'; results=root/'results'
frames={name:pd.read_csv(data/(name+'.csv')) for name in ['qe_train','qe_validation','qe_test','qnli_train','qnli_validation','qnli_test']}
for task,key in [('qe','group'),('qnli','text_a')]:
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        x,y=frames[task+'_'+a],frames[task+'_'+b]
        shared=set(x[key].dropna()) & set(y[key].dropna())
        assert not shared, f'{task}: {a}/{b} share {len(shared)} {key} values'
for path in sorted(results.glob('*_test/metrics.json')):
    m=json.loads(path.read_text(encoding='utf-8')); p=pd.read_csv(path.parent/'predictions.csv')
    assert len(p)>0 and p.sample_id.is_unique, path
    assert abs(accuracy_score(p.gold,p.prediction)-m['accuracy'])<1e-12, path
    assert abs(f1_score(p.gold,p.prediction,labels=m['labels'],average='macro',zero_division=0)-m['macro_f1'])<1e-12, path
    prob=p.filter(like='probability_').to_numpy()
    assert prob.shape[1]==len(m['labels']) and np.allclose(prob.sum(axis=1),1), path
    print('OK',path.parent.name,len(p))
print('Split isolation and saved metrics verified')
