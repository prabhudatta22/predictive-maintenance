# Engine Predictive Maintenance (MLOps Capstone)

Classifies whether an engine **needs maintenance (1)** or is **operating normally (0)** from six sensor
readings, with an automated ML pipeline (GitHub Actions + MLflow) and a Streamlit app.

## Repository structure
```
predictive-maintenance/
├── data/engine_data.csv              # registered dataset
├── src/
│   ├── config.py                     # paths, expected columns, settings
│   ├── data_register.py              # 1. validates expected columns + prints summary
│   ├── data_prep.py                  # 2. cleans data, stratified train/test split -> data/prepared/
│   └── train.py                      # 3. GridSearchCV over 6 models, MLflow tracking, saves best model
├── models/                           # best_model.joblib + model_metadata.json (committed by the pipeline)
├── app/app.py                        # Streamlit app (loads models/best_model.joblib)
├── notebooks/Predictive_Maintenance_EDA_and_Modeling.ipynb
├── reports/                          # model_comparison.csv + figures
├── requirements.txt                  # deployment dependencies (Streamlit Community Cloud)
├── requirements-pipeline.txt         # pipeline dependencies (GitHub Actions)
├── requirements-notebook.txt         # extra libraries for the EDA notebook (SciPy, statsmodels, SHAP, plotting)
└── .github/workflows/pipeline.yml    # automated end-to-end workflow
```

## Pipeline (`.github/workflows/pipeline.yml`)
Triggered on every push to `main`, or manually (**Actions → ML Pipeline → Run workflow**).

| Job | What it does | Hand-off |
|---|---|---|
| 1. register | `src/data_register.py`: validates columns, dtypes, target, prints summary | fails the run if data is invalid |
| 2. prepare | `src/data_prep.py`: cleans, splits 80/20 stratified | uploads **`prepared-data`** artifact |
| 3. train | downloads the artifact, runs `src/train.py`, logs to MLflow | uploads **`mlflow-tracking`** artifact; **commits the best model to `main`** |

The model commit uses `[skip ci]` and `paths-ignore: models/**`, so it doesn't trigger another run.

## Run locally
```bash
pip install -r requirements-pipeline.txt
python src/data_register.py
python src/data_prep.py
python src/train.py
mlflow ui --backend-store-uri sqlite:///mlflow.db     # view experiments at http://127.0.0.1:5000
pip install -r requirements.txt && streamlit run app/app.py
```

## Deploy on Streamlit Community Cloud
1. Push this repository to GitHub (public), and let the pipeline run once.
2. On share.streamlit.io: **Create app → Deploy a public app from GitHub** → pick this repo, branch `main`,
   main file path `app/app.py`. Under **Advanced settings**, choose **Python 3.12**.
3. Deploy. Sample input that returns *Operating normally*: Engine RPM 1500, other fields at their defaults.

## Results (current model)
Gradient Boosting (learning_rate 0.05, max_depth 2, 200 trees): test ROC-AUC 0.702, recall for faulty engines 0.852,
accuracy 0.669 (majority-class baseline: 0.630). See `reports/model_comparison.csv`.
