# California House Price Predictor (Task 1: Linear Regression)
Live Demo: https://california-house-price-predictor-n45zzqnqdqtckkhihvp3qb.streamlit.app/

End-to-end ML workflow on the California Housing dataset: EDA, data preparation, training, evaluation, model saving and a small web UI.

## Results (test set, 20%)
| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Baseline (mean) | 0.906 | 1.145 | -0.000 |
| Linear Regression | 0.533 | 0.746 | 0.576 |

Target unit: $100,000.

## Files
- `task1_ml_linear_regression.ipynb`: code, plots and comments
- `report/task1_report.pdf`: summary report
- `report/task1_slides.pdf`: slide deck of findings
- `data/california_housing.csv`: 20,640 rows, same columns as scikit-learn's `fetch_california_housing`
- `models/linear_regression_model.pkl`: saved LinearRegression model
- `app.py`: Streamlit prediction UI

## Run (Python 3.11+)
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook task1_ml_linear_regression.ipynb
streamlit run app.py
```

## Data source
Pace, R. K. and Barry, R. (1997), Sparse Spatial Autoregressions, Statistics and Probability Letters, 33, 291-297.
CSV copy obtained from the CodeSignal-Learn `course_building-aws-sagemaker` GitHub release v7.
