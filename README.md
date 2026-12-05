# Titanic Survival Prediction

A beginner friendly supervised classification project that estimates whether a passenger survived the Titanic disaster. It compares a depth-limited Decision Tree with a 100-tree Random Forest using a held-out test set.

## Objectives

- Inspect the data with Pandas and explain important patterns with charts.
- Handle missing numeric and categorical values and encode text categories.
- Train and evaluate two classifiers fairly using the same split and preprocessing steps.
- Save a complete reusable preprocessing and model pipeline.

## Dataset

Download the CSV from [Kaggle: Titanic Dataset](https://www.kaggle.com/datasets/yasserh/titanic-dataset). Place the downloaded `Titanic-Dataset.csv` in `dataset/`. The project also recognizes `titanic.csv` and `train.csv`. It expects the passenger columns `Survived`, `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, and `Embarked`. Kaggle may require an account to download; do not put credentials in this project. You can override the path with `TITANIC_CSV` (for example, PowerShell: `$env:TITANIC_CSV="C:\data\Titanic-Dataset.csv"`).

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Jupyter Notebook.

## Project structure

```text
dataset/                    Put the downloaded CSV here
notebooks/titanic_analysis.ipynb
src/config.py               Shared paths and feature list
src/preprocessing.py        Dataset loading and preprocessing
src/train.py                Training, evaluation and saved charts
src/predict.py              Load pipeline and predict one passenger
models/                     Saved best pipeline after training
outputs/figures/            Charts created by training
outputs/evaluation_results.txt
outputs/feature_importance.csv
main.py                     Convenience training entry point
requirements.txt
DISCUSSION_PREPARATION.md
```

## Installation (Windows)

From the project directory, run:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Download the Kaggle CSV and save it as `dataset\Titanic-Dataset.csv`. Then train and evaluate:

```powershell
python main.py
```

Open the notebook with:

```powershell
jupyter notebook notebooks\titanic_analysis.ipynb
```

Run the notebook cells from top to bottom. It prints tables and shows charts in the notebook.

## Workflow

1. Load and inspect the CSV, identify `Survived` as the target.
2. Explore survival counts, outcomes by sex and class, age/fare distributions, missingness, and numeric correlations.
3. Use `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`, `Sex`, and `Embarked`. PassengerId is an identifier; Name, Ticket, and Cabin are omitted from this simple baseline.
4. Split 80% train / 20% test, with `random_state=42` and stratification. Each model has its own Scikit-learn Pipeline. Median and most-frequent imputers and OneHotEncoder are fitted only during pipeline fitting on training data, avoiding test-set leakage.
5. Train a Decision Tree (`max_depth=4`) and Random Forest (`n_estimators=100`), then calculate accuracy, precision, recall, F1, confusion matrices, and classification reports on the same test rows.
6. Choose the saved pipeline by test F1 score (ties favor Random Forest), save its full preprocessing and classifier to `models/best_model.joblib`, and save plots/results under `outputs/`.
7. Inspect Random Forest feature importance and predict a new passenger.

Precision and recall are calculated for the positive class, `Survived=1`. Feature importance describes how the fitted forest used splits; it does not prove cause or historical truth. Metrics are estimates from one stratified test split and may change with the dataset version.

## Run a sample prediction

After training:

```powershell
python src\predict.py --pclass 3 --sex female --age 29 --sibsp 0 --parch 0 --fare 15 --embarked S
```

`--model` can point to a different saved pipeline. Each input must include the seven model features. Missing age/fare/embarked values can be passed through Python as `None` and imputed. The printed probability is the predicted class probability, not a guarantee.

## Results

The exact results are calculated from actual test predictions each run and written to `outputs/evaluation_results.txt`. No numbers are hardcoded. The script selects the best saved model by F1 and prints both models' metrics and reports. The notebook provides the same side-by-side comparison.

## Conclusion

The workflow demonstrates the full classification process from data inspection through evaluation and model reuse. The Decision Tree is easier to visualize; Random Forest combines many trees and often generalizes better. The actual test metrics in the generated results file determine which model is selected for prediction.
