# NLP 模型选择决策指南

## 推荐顺序

1. 先用 TF-IDF + Naive Bayes 建 baseline。
2. 如果需要更强传统模型，用 TF-IDF + Logistic Regression。
3. 如果类别语义相近、混淆严重，再考虑 BERT / DistilBERT。
4. 如果数据很大，先抽样，再分批处理，最后决定是否全量训练。

## 什么时候用基础版？

- 快速验证
- 没有 GPU
- 任务主要靠关键词区分类别
- 需要可解释
- 需要训练快、预测快

## 什么时候用升级版？

- 类别之间语义很相近
- 传统模型 confusion matrix 显示严重混淆
- 需要理解上下文或否定关系
- 有足够算力
- 对准确率要求更高

## 数据很多时怎么办？

不要一开始全量训练复杂模型。

正确流程：

1. 抽样 1 万到 5 万条跑通流程。
2. 用基础版建立 baseline。
3. 看 F1-score 和 confusion matrix。
4. 如果效果足够，保留轻量模型。
5. 如果效果不够，再升级 Logistic Regression 或 BERT。
6. 超大数据用 chunksize 分块读取。
