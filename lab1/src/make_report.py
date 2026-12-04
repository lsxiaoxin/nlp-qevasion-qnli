"""Generate a Markdown report draft strictly from saved experimental outputs."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'results'
def read(path): return json.loads((R/path).read_text(encoding='utf-8'))
def metric(name): return read(name+'/metrics.json')
def short(s, n=160): return str(s).replace('\n',' ').replace('|','/').strip()[:n]
qe_best=read('qe_selected.json')['best_tfidf']; qn_best=read('qnli_selected.json')['best_tfidf']
models=[('QEvasion 多数类','qe_majority_test'),('QEvasion TF-IDF','qe_'+qe_best+'_test'),('QEvasion 句向量','qe_sentence_transformer_test'),('QNLI 多数类','qnli_majority_test'),('QNLI TF-IDF','qnli_'+qn_best+'_test'),('QNLI 句向量','qnli_sentence_transformer_test')]
for _, name in models:
    if not (R/name/'metrics.json').exists(): raise SystemExit('Missing result: '+name)
transfer=read('direct_transfer/metrics.json'); leak=read('qe_leakage.json'); stats=read('statistics.json')
qe_st=metric('qe_sentence_transformer_test'); qe_tf=metric('qe_'+qe_best+'_test')
bestname='qe_sentence_transformer_test' if metric('qe_sentence_transformer_validation')['macro_f1']>=metric('qe_'+qe_best+'_validation')['macro_f1'] else 'qe_'+qe_best+'_test'
best=metric(bestname)
lines=['# 对话问答回避检测与跨场景迁移分析','', '本报告由真实运行结果整理，学生姓名、学号、运行截图及人工复核结论请在提交前补充。','', '## 一、任务与数据','', '使用 QEvasion 政治采访问题及回答预测回答清晰度，标签为 Clear Reply、Ambivalent 和 Clear Non-Reply。迁移数据采用 GLUE QNLI，输入为问题与候选句，目标为 entailment 或 not_entailment。二者均为文本对任务，但标签语义不同。','', f"QEvasion 官方训练和测试集中有 {leak['original_train_test_shared_urls']} 个来源 URL 重合；排除训练集中 {leak['excluded_train_rows']} 条来自测试采访的数据，再按 URL 对剩余样本划分训练与验证。原始测试集保留；检查结果显示训练与验证、训练候选与测试的 URL 重合数均为 0。URL 只能近似识别采访来源，不能保证排除所有改写和语义重复。",'', 'QNLI 官方测试集无公开标签，本实验将官方 validation 按问题分组切为验证和测试；从官方训练集分层抽取 6000 条。此处 100% 表示这 6000 条，而非原始全部训练数据。随机种子为 42。','', '|划分|样本数|问题平均词数|回答/句子平均词数|重复文本对|','|---|---:|---:|---:|---:|']
for s in stats: lines.append(f"|{s['split']}|{s['rows']}|{s['mean_question_words']:.1f}|{s['mean_answer_words']:.1f}|{s['duplicate_pairs']}|")
lines += ['', '### 为什么使用 Macro-F1','', '回答清晰度的类别分布并不均匀，尤其是明确不回答的样本少。如果只看准确率，模型即使倾向把大部分回答都预测成数量最多的类别，也可能得到看似较高的分数，却无法说明它是否真正识别少数类别。Macro-F1 先分别计算各类别的精确率和召回率形成 F1，再对类别做不加权平均，因此每个类别都会影响总体结果，能够揭示模型忽视少数类的问题。与此同时，Macro-F1 不反映各类样本量，也可能受小类别的少数误判明显影响，所以本实验同时报告准确率、类别级指标和混淆矩阵，并结合支持数解释结果。','', '## 二、模型和实验设置','', '使用多数类基线、TF-IDF（unigram 与 unigram+bigram）加逻辑回归，以及预训练 all-MiniLM-L6-v2 句向量加逻辑回归。TF-IDF 参数依据验证集 Macro-F1 选择，逻辑回归使用类别平衡权重，最大迭代次数为 1000。句向量分别编码问题和回答，拼接两个向量、绝对差和逐维乘积；每段文本最多 256 个 token，长回答可能被截断。每种方法使用相同划分。随机种子、数据版本、参数和逐条预测保存在 results 中。','', '## 三、结果','', '|任务与模型|Accuracy|Macro-P|Macro-R|Macro-F1|','|---|---:|---:|---:|---:|']
for title,name in models:
    m=metric(name); lines.append(f"|{title}|{m['accuracy']:.4f}|{m['macro_precision']:.4f}|{m['macro_recall']:.4f}|{m['macro_f1']:.4f}|")
lines += [f"|QNLI 原模型直接迁移（探索性映射）|{transfer['accuracy']:.4f}|—|—|{transfer['macro_f1']:.4f}|",'',f'按 QEvasion 验证集 Macro-F1 选择的最佳方法为 `{bestname}`；其测试集类别指标如下：','', '|类别|样本数|Precision|Recall|F1|','|---|---:|---:|---:|---:|']
for label in best['labels']:
    d=best['classification_report'][label]; lines.append(f"|{label}|{int(d['support'])}|{d['precision']:.4f}|{d['recall']:.4f}|{d['f1-score']:.4f}|")
hard=min(best['labels'],key=lambda x:best['classification_report'][x]['f1-score'])
delta={label:qe_st['classification_report'][label]['f1-score']-qe_tf['classification_report'][label]['f1-score'] for label in best['labels']}
largest=max(delta,key=delta.get)
lines += ['',f"按所选模型的测试集 F1，最难的类别为 {hard}（F1={best['classification_report'][hard]['f1-score']:.4f}，样本数 {int(best['classification_report'][hard]['support'])}）。句向量相对 TF-IDF 的类别 F1 差值最大的是 {largest}（{delta[largest]:+.4f}）；这是同一测试集上的描述性比较，不代表差异具有统计显著性。"]
lines += ['', f"验证集确定的 TF-IDF 设置为 QEvasion `{qe_best}`、QNLI `{qn_best}`。多数类准确率可能高于其他模型，但少数类无法被预测；因此需结合 Macro-F1 而非仅按准确率排序。不同任务的指标不能直接视为相同难度下的优劣比较。",'', '### 图表','', '图1：训练集 clarity 标签分布。图中显示三个类别的样本数量不同，Ambivalent 占比较高，Clear Non-Reply 较少。这种不均衡会影响多数类基线及少数类召回率，解释结果时需要同时查看各类支持数。','', '![标签分布](results/label_distribution.png)','', '图2：不同标签的回答长度分布。图中按词数统计训练集回答，并将超过 1000 词的值截断到 1000 以便展示。回答通常长于问题，句向量模型对超过最大 token 数的文本会发生截断，可能遗漏后段信息。','', '![回答长度](results/answer_lengths.png)','', '图3：细粒度回避类型分布。图中按训练集 evasion_label 统计细粒度类别，不同标签样本量差异可影响后续层级分类分析。测试集细粒度标签缺失，不能假设其可用于细粒度测试评估。','', '![细粒度标签分布](results/evasion_distribution.png)','', '### 直接迁移的解释','', '本实验将原模型的 Clear Reply 输出映射为 entailment，另外两类映射为 not_entailment，只用作探索性代理，并未用 QNLI 标签训练原模型。QNLI 的句子蕴含与回答是否回避并不等价，因此该指标不能当作严格同标签零样本性能，也不能仅据此断言迁移带来提升或退化。适配后训练使用 QNLI 自己的标签，比较的重点是输入接口、特征和评估流程能否复用。','', '### 误判案例','', '下面是按验证集选出的 QEvasion 方法在测试集上的真实错误记录。摘录仅为定位原文，具体原因是供人工核实的候选解释，不能仅凭摘录断定标注错误。','', '|样本|问题摘录|回答摘录|真实标签|预测标签|待核实方向|','|---|---|---|---|---|---|']
pred=pd.read_csv(R/bestname/'predictions.csv'); pred[['text_a','text_b','group','president']]=pred[['text_a','text_b','group','president']].astype(object).fillna(''); wrong=pred[pred.gold.ne(pred.prediction)].copy()
qe_train=pd.read_csv(ROOT/'data'/'qe_train.csv')
fig,ax=plt.subplots(figsize=(8,4))
for label in ['Clear Reply','Ambivalent','Clear Non-Reply']:
    vals=qe_train.loc[qe_train.label.eq(label),'text_a'].fillna('').str.split().str.len().clip(upper=80)
    ax.hist(vals,bins=25,alpha=.45,label=label)
ax.set(title='QEvasion question length by label',xlabel='Words (capped at 80 for display)',ylabel='Samples'); ax.legend(); fig.tight_layout(); fig.savefig(R/'question_lengths.png',dpi=150); plt.close(fig)
qe_train.groupby('president',dropna=False).agg(samples=('label','size'),mean_answer_words=('text_b',lambda s:s.fillna('').str.split().str.len().mean())).to_csv(R/'qe_training_president_stats.csv',encoding='utf-8-sig')
if 'group' in pred:
    grouped=[{'group':name,'samples':len(g),'accuracy':(g.gold==g.prediction).mean(),'macro_f1':f1_score(g.gold,g.prediction,labels=best['labels'],average='macro',zero_division=0)} for name,g in pred.groupby('group',dropna=False)]
    pd.DataFrame(grouped).to_csv(R/'qe_test_interview_stats.csv',index=False,encoding='utf-8-sig')
wrong['pair']=wrong.gold.astype(str)+' → '+wrong.prediction.astype(str)
picked=wrong.drop_duplicates('pair').head(5)
if len(picked)<5: picked=pd.concat([picked,wrong.drop(picked.index).head(5-len(picked))])
reasons={
    'qe_test-0':'回答提及朝鲜试验和外交，但未清楚说明所问红线的具体状态，可能被相关词汇误导。',
    'qe_test-11':'回答对部队作用和讨论安排提供了一般信息，同时表示细节稍后确定；部分信息与完整回答的边界值得复核。',
    'qe_test-16':'回答承认未带赦免标准，并讨论程序与数量；其提供的部分信息与未直接解释理念之间存在边界。',
    'qe_test-29':'回答开头明确不愿回答假设问题，随后长篇讨论伊朗及外交，可能掩盖拒答信号。',
    'qe_test-32':'回答转向油价和国内议题，并表示不会介入竞选；共同话题词不能证明其解释了支持原因。',
}
for _,r in picked.iterrows(): lines.append(f"|{r['sample_id']}|{short(r['text_a'],100)}|{short(r['text_b'],160)}|{r['gold']}|{r['prediction']}|{reasons.get(r['sample_id'],'结合完整回答检查是否部分回答、主题转移或边界模糊。')}|")
length=pred.text_b.astype(str).str.split().str.len(); pred['length_group']=pd.cut(length,bins=[-1,128,512,float('inf')],labels=['≤128','129–512','>512'])
lines += ['', '按回答词数分组（词数不等于 token 数）：','', '|回答词数|样本数|Macro-F1|','|---|---:|---:|']
for name,g in pred.groupby('length_group',observed=True): lines.append(f"|{name}|{len(g)}|{f1_score(g.gold,g.prediction,labels=best['labels'],average='macro',zero_division=0):.4f}|")
missing_president=int(pred.president.eq('').sum()) if 'president' in pred else len(pred)
lines += ['', '图4：不同清晰度标签的问题长度分布。图中以词数近似衡量问题长度，并将超过 80 词的样本截断显示。问题长度本身无法决定回答是否回避，但该分布有助于检查文本输入特征和极端长度。','', '![问题长度](results/question_lengths.png)']
lines += ['', f'分组结果仅供探索，个别组样本量较小或缺少类别时波动较大。测试集中 president 字段缺失 {missing_president}/{len(pred)} 条，因此无法可靠比较各总统测试表现。训练集总统分布和测试集按采访来源的统计分别保存在 `results/qe_training_president_stats.csv` 与 `results/qe_test_interview_stats.csv`。','', '## 四、结论与局限','', '本实验将政治采访回答是否回应问题视为文本对分类，与普通情感分类相比，模型不仅要识别回答的态度，还要判断回答是否提供了问题所要求的信息。部分回答、隐式回答和话题转移会使类别边界变得模糊，长回答截断也可能丢失关键证据。传统 TF-IDF 能建立快速、可解释的词汇基线，但可能依赖表面词语；句向量引入预训练语义表示，其相对表现应以表中实测的类别指标为准。类别不平衡使多数类准确率不能单独代表模型质量，混淆矩阵和误判分析可以补充对少数类的判断。迁移实验复用了统一的 text_a、text_b、label 接口和同一评估流程，但 QNLI 的蕴含标签与原任务的清晰度标签不同，探索性映射不能消除这种语义差异。工程上，官方数据划分存在相同采访 URL，实验排除相关训练样本后再按采访分组，并保存随机种子、数据划分和预测；URL 分组仍不能完全防止语义重复。下一步可复核错误样本、测试长文本处理方法，并在 Lab 2 中以相同测试集比较 10%、30% 和 100% 的标注数据。','', '## 参考文献','', '1. Thomas K, Filandrianos G, Lymperaiou M, et al. “I Never Said That”: A dataset, taxonomy and baselines on response clarity classification. Findings of EMNLP 2024. https://aclanthology.org/2024.findings-emnlp.300/','2. QEvasion 数据集：https://huggingface.co/datasets/ailsntua/QEvasion','3. GLUE / QNLI 数据集：https://huggingface.co/datasets/nyu-mll/glue','4. Sentence-BERT: https://aclanthology.org/D19-1410/','', '提交前需将结果与图表填入课程提供的 Word 模板，补充真实运行截图、个人信息，并人工检查案例分析。']
(ROOT/'Lab1_实验报告草稿.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Wrote',ROOT/'Lab1_实验报告草稿.md')
