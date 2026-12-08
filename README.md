# Bank Customer Churn Prediction

A binary classification project that uses customer account and activity data to identify customers who leave a bank. The project compares four classifiers and ranks them by F1 for the churn class.

## Reference paper and dataset

- **Reference paper** — Singh et al. (2024), *Investigating Customer Churn in Banking: A Machine Learning Approach and Visualization App for Data Science and Management*. The article appeared in the March 2024 journal issue after online publication in September 2023. [Publisher page](https://www.sciencedirect.com/science/article/pii/S2666764923000401) · [PDF](article/bank_customer_churn_article.pdf)
- **Dataset** — The raw [Churn Modelling dataset on Kaggle](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) contains 10,000 customers and 14 columns. The target `Exited` is 1 for the 2,037 customers who left and 0 for the 7,963 who stayed.

## Notebook workflow

1. Inspect data types, missing values, duplicates and invalid values. Remove `RowNumber`, `CustomerId` and `Surname`.
2. Explore churn rates by customer group and compare feature distributions by churn status.
3. One-hot encode `Geography` and `Gender`. Use a stratified 70/30 train–test split with `random_state=42`. Fit the scaler on the training set and apply it to both KNN and SVM inputs.
4. Train KNN, Decision Tree, SVM with an RBF kernel, and AdaBoost. Evaluate all models on the same 3,000 test records.

## Results

Precision, Recall and F1 refer to the churn class (`Exited = 1`).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **SVM (RBF)** | 0.7933 | 0.4953 | **0.7741** | **0.6041** | 0.8634 |
| AdaBoost | **0.8637** | **0.7672** | 0.4746 | 0.5865 | **0.8653** |
| Decision Tree | 0.8400 | 0.6415 | 0.4861 | 0.5531 | 0.7988 |
| KNN | 0.8210 | 0.5979 | 0.3699 | 0.4570 | 0.7828 |

SVM ranked first by churn F1 and identified 473 of the 611 customers who left. Its precision of 49.53% means roughly half of the customers it flagged actually left. AdaBoost achieved the highest accuracy and ROC-AUC on this split. [Full results CSV](results/model_results.csv)

![Horizontal bar chart comparing test F1 scores for the four classifiers](reports/10_model_f1_comparison.png)

[ROC curves](reports/11_model_roc_curves.png) · [SVM confusion matrix](reports/12_best_model_confusion_matrix.png)

## Run locally

From the project root, activate your Python environment and run:

```bash
python -m pip install -r requirements.txt
jupyter notebook main.ipynb
```

Run all cells in order. The notebook reads `data/raw/Churn_Modelling.csv`, writes the cleaned CSV to `data/processed/`, saves charts to `reports/`, exports the comparison table to `results/`, and saves the trained model bundle to `models/`.

## Project files

| Path | Contents |
| --- | --- |
| `main.ipynb` | Data inspection, cleaning, analysis, model training and evaluation |
| `data/raw/` | Original dataset |
| `data/processed/` | Cleaned dataset |
| `reports/` | Exploratory and model evaluation charts |
| `results/` | Model comparison CSV |
| `models/churn_models.pkl` | Four trained models, scaler, encoded feature order, and categorical levels |
| `article/` | Reference paper PDF |
| `requirements.txt` | Python dependencies |
