"""Check deterministic data selections and recompute the held-out metrics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

root=Path(__file__).resolve().parents[1]; out=root/'results'
cfg=json.loads((out/'experiment_config.json').read_text(encoding='utf-8'))
validation=pd.read_csv(root.parent/'lab1'/'data'/'qnli_validation.csv')
test=pd.read_csv(root.parent/'lab1'/'data'/'qnli_test.csv')
assert not set(validation.text_a)&set(test.text_a)
for s in cfg['seeds']:
    small=pd.read_csv(out/f'p010_seed{s}'/'train_ids.csv')
    medium=pd.read_csv(out/f'p030_seed{s}'/'train_ids.csv')
    assert len(small)==round(cfg['train_pool_size']*.1)
    assert len(medium)==round(cfg['train_pool_size']*.3)
    assert small.sample_id.is_unique and medium.sample_id.is_unique
    assert set(small.sample_id)<=set(medium.sample_id)
    print('nested stratified samples OK',s,len(small),len(medium))
full=pd.read_csv(out/'p100_seed42'/'train_ids.csv')
assert len(full)==cfg['train_pool_size'] and full.sample_id.is_unique
for item in cfg['manifests']:
    d=out/item['run']
    for split,ground in [('validation',validation),('test',test)]:
        pred=pd.read_csv(d/(split+'_predictions.csv'))
        m=json.loads((d/(split+'_metrics.json')).read_text(encoding='utf-8'))
        assert pred.sample_id.tolist()==ground.sample_id.tolist()
        assert abs(accuracy_score(pred.gold,pred.prediction)-m['accuracy'])<1e-12
        assert abs(f1_score(pred.gold,pred.prediction,labels=['entailment','not_entailment'],average='macro')-m['macro_f1'])<1e-12
        assert np.allclose(pred.filter(like='probability_').sum(axis=1),1)
    print('metrics OK',item['run'])
print('All checks passed')
