# NLP 项目操作清单

## 1. 明确任务

- 输入文本是哪一列？
- 标签列是哪一列？
- 是二分类还是多分类？
- 最终结果给谁看？

## 2. 检查数据

- 数据量有多少？
- 是否有缺失值？
- 是否有重复值？
- 类别是否平衡？
- 文本是短文本还是长文本？

## 3. 选择方案

- 快速验证：TF-IDF + Naive Bayes
- 更强传统模型：TF-IDF + Logistic Regression
- 语义复杂：BERT / DistilBERT
- 数据太大：分块读取 + 抽样实验

## 4. 建模注意

- 训练集用 fit_transform
- 测试集只能用 transform
- 不要在测试集上重新 fit vectorizer
- 保存 model、vectorizer、label_encoder

## 5. 评估

- Accuracy
- Precision
- Recall
- F1-score
- Macro F1
- Confusion Matrix
