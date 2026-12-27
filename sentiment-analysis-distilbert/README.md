# Sentiment Classification with DistilBERT

Fine-tunes `distilbert-base-uncased` to label product reviews as positive (1) or negative (0). M.Tech NLP mini project.

## Pipeline
```mermaid
flowchart LR
  A[Title + SEP + Review] --> B[Tokenizer, 128] --> C[DistilBERT] --> D[Weighted cross-entropy] --> E[Label and confidence]
```

## Data
44,798 reviews: 39,074 positive, 5,724 negative. Stratified split: 33,598 train, 6,720 validation, 4,480 test. The dataset is not included.

## Results (test set)
| Metric | Value |
|---|---|
| Accuracy | 0.9897 |
| AUC-ROC | 0.9934 |
| Negative class F1 | 0.96 |
| Positive class F1 | 0.99 |

Training: AdamW, learning rate 2e-5, linear warmup, batch size 32, 7 epochs. The checkpoint with the best validation accuracy is kept.

## Run
In Google Colab with a GPU, add `reviews.csv` (columns `ID, Review_Title, Review, Rating`) and `test.csv` (same, without `Rating`), then run the cells in order. Predictions are saved as CSV.

## Limitations and next steps
- Many reviews are very short, so repeated texts may appear in both train and test and raise the scores. Remove duplicates and re-check.
- Select the checkpoint by macro F1, not accuracy, because the classes are imbalanced.
- Add a TF-IDF + logistic regression baseline.
