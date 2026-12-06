# Medical Insurance Cost Predictor

A small machine learning project that estimates yearly medical insurance charges from a few personal details. The model is trained in a Jupyter notebook and served through a Streamlit web app.

## Features

- Predicts the yearly insurance charge from age, BMI, number of children, sex, smoker status and region
- Shows the monthly cost as well
- Compares the same person as a smoker and as a non-smoker
- Clean, responsive interface with live updates as you change any input

## Dataset

[Medical Cost Personal Dataset](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv) with 1,338 rows and these columns:

| Column | Type | Description |
|---|---|---|
| `age` | number | Age of the person |
| `sex` | category | female / male |
| `bmi` | number | Body mass index |
| `children` | number | Number of children covered |
| `smoker` | category | yes / no |
| `region` | category | northeast / northwest / southeast / southwest |
| `charges` | number | **Target**: yearly medical cost in USD |

## How the model was built

1. Encoded `sex`, `smoker` and `region` with `LabelEncoder`
2. Split the data 80% train / 20% test (`random_state=42`)
3. Scaled the features with `StandardScaler`
4. Compared Linear Regression, Polynomial Regression (degree 2), Ridge and Lasso
5. Saved the Ridge model with `joblib` as `Model.pkl`

### Results (R² score on the test set)

| Model | R² score |
|---|---|
| Linear Regression | 78.33% |
| Polynomial (degree 2) + Linear Regression | 86.78% |
| Polynomial (degree 2) + Ridge (alpha=1.0) | 86.78% |
| Polynomial (degree 2) + Lasso (alpha=1.0) | 86.78% |

Adding polynomial features gave the biggest improvement. Smoking status is by far the strongest factor in the cost.

## Project structure

```
.
├── app.py          # Streamlit web app
├── Model.pkl       # Trained Ridge model
├── model.ipynb     # Notebook used to train the model
└── README.md
```

## Run it locally

1. Clone the repository
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>
   ```

2. Install the requirements
   ```bash
   pip install streamlit scikit-learn numpy joblib
   ```

3. Start the app
   ```bash
   streamlit run app.py
   ```

The app opens in your browser at `http://localhost:8501`.

## Important notes

- `app.py` rebuilds the scaling step using the mean and standard deviation of the training data (from the 80/20 split with `random_state=42`), so only `Model.pkl` is needed. If you retrain the model with a different split, update `MEAN` and `SCALE` in `app.py`.
- The encoding in the app matches `LabelEncoder` (A to Z order): `female=0, male=1`, `no=0, yes=1`, `northeast=0, northwest=1, southeast=2, southwest=3`.
- Use the same scikit-learn version for running the app as the one used to save `Model.pkl`, otherwise loading the model may show a warning or fail.

## Disclaimer

This project is for learning. The estimate comes from a small public dataset and is **not** a real insurance quote.

## Tech stack

Live : https://health-insurance-cost-predic.streamlit.app/

Python, pandas, scikit-learn, Streamlit, joblib
