# ML and Deep Learning Model Comparison

Models are ranked by macro F1 score. Macro F1 gives equal importance to each sentiment class.

|   rank | model                   |   accuracy |   precision_macro |   recall_macro |   f1_macro |   f1_weighted |
|-------:|:------------------------|-----------:|------------------:|---------------:|-----------:|--------------:|
|      1 | DistilBERT              |     0.8810 |            0.7017 |         0.7455 |     0.7133 |        0.8925 |
|      2 | Logistic Regression     |     0.8202 |            0.6095 |         0.6841 |     0.6333 |        0.8413 |
|      3 | Linear SVM              |     0.8589 |            0.6292 |         0.6287 |     0.6289 |        0.8584 |
|      4 | Multinomial Naive Bayes |     0.8607 |            0.7109 |         0.4911 |     0.5123 |        0.8216 |
