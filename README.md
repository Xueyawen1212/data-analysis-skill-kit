# NLP Text Classification Skill

这个模块用于处理文本分类任务，例如新闻分类、评论分类、客服工单分类、内容标签分类等。

## 基础版

适合快速验证、关键词明显、数据量中小、没有 GPU 的情况。

文件：

- `level1_tfidf_naive_bayes.py`
- `level2_tfidf_logistic_regression.py`

## 升级版

适合类别语义相近、传统模型混淆严重、有 GPU 或需要更高准确率的情况。

文件：

- `level4_bert_text_classification_template.py`

## 大数据处理

如果数据很大，一次性读不进内存，使用：

- `batch_processing_template.py`
