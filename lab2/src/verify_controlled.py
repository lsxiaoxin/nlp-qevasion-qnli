"""Validate paired samples, predictions, saved metrics, and ablation consistency."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,accuracy_score

r=Path(__file__).resolve().parents[1]; c=r/'results'/'controlled'; data=r.parent/'lab1'/'data'
frames={s:pd.read_csv(data/f'qnli_{s}.csv') for s in ['train','validation','test']}
for seed in [11,22,33]:
    a=pd.read_csv(c/f'p010_seed{seed}'/'train_ids.csv');b=pd.read_csv(c/f'p030_seed{seed}'/'train_ids.csv')
    assert len(a)==600 and len(b)==1800 and set(a.sample_id)<=set(b.sample_id)
    for df in (a,b): assert df.sample_id.is_unique and set(df.sample_id)<=set(frames['train'].sample_id)
for path in c.rglob('*_metrics.json'):
    split=path.name.replace('_metrics.json',''); m=json.loads(path.read_text(encoding='utf8'))
    pred=pd.read_csv(path.with_name(split+'_predictions.csv')); reference=frames[split]
    assert pred.sample_id.tolist()==reference.sample_id.tolist()
    assert pred.gold.tolist()==reference.label.tolist()
    assert abs(m['macro_f1']-f1_score(pred.gold,pred.prediction,labels=['entailment','not_entailment'],average='macro'))<1e-12
    assert abs(m['accuracy']-accuracy_score(pred.gold,pred.prediction))<1e-12
    assert np.allclose(pred.filter(like='probability_').sum(axis=1),1)
full=pd.read_csv(c/'p100_seed42'/'minilm'/'test_predictions.csv')
ablation=pd.read_csv(c/'ablation'/'pair'/'test_predictions.csv')
assert full.prediction.tolist()==ablation.prediction.tolist()
boot=json.loads((c/'bootstrap.json').read_text(encoding='utf8'))
assert boot['test_rows']==len(frames['test']) and boot['question_clusters']==frames['test'].text_a.nunique()
print('Validated paired nested samples, all predictions and metrics, complete-data ablation, and bootstrap grouping.')
