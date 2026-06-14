# Customer Churn Prediction Using ML

A machine learning project that predicts whether a telecom customer is likely to churn, based on their demographic information, account details, and the services they have subscribed to. The project covers the full ML lifecycle — from data cleaning and exploratory analysis to model training, tuning, evaluation, and an app for making predictions on new data.

## Project Structure

```
customer-churn-prediction/
├── app/                # Web app for serving predictions
├── data/               # Dataset(s) used for training
├── notebooks/          # Jupyter notebook(s) with EDA, preprocessing, and modeling
├── requirements.txt    # Python dependencies
└── README.md
```

## Dataset

The project uses the **Telco Customer Churn** dataset (7,043 customer records, 21 columns), which includes:

- **Demographics**: gender, senior citizen status, partner, dependents
- **Account information**: tenure, contract type, payment method, billing
- **Services subscribed**: phone, internet, online security, tech support, streaming, etc.
- **Charges**: monthly charges, total charges
- **Target variable**: `Churn` (Yes/No)

## Workflow

1. **Data Loading & Understanding** – Inspecting shape, data types, and missing values.
2. **Data Cleaning** – Dropping the `customerID` column and fixing blank values in `TotalCharges`.
3. **Exploratory Data Analysis (EDA)**
   - Distribution plots and box plots for numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`)
   - Correlation heatmap
   - Count plots for categorical features
4. **Data Preprocessing**
   - Label encoding of the target and categorical features (encoders saved for reuse)
   - Train/test split (80/20)
   - Handling class imbalance with **SMOTE**
5. **Model Training** – Comparing Decision Tree, Random Forest, and XGBoost using 5-fold cross-validation.
6. **Model Evaluation** – Accuracy, confusion matrix, and classification report on the test set.
7. **Hyperparameter Tuning** – Grid search on the Random Forest model, optimized for recall.
8. **Model Persistence** – Saving the final model and encoders as `.pkl` files for reuse.
9. **Prediction App** – A simple app that loads the saved model and encoders to predict churn for new customer data.

## Model Performance

| Model         | Cross-Validation Accuracy |
|---------------|---------------------------|
| Decision Tree | ~0.78                      |
| Random Forest | ~0.84                      |
| XGBoost       | ~0.83                      |

**Random Forest** was selected as the best-performing model and tuned further using `GridSearchCV`.

**Tuned Random Forest (test set):**

| Metric    | Class 0 (No Churn) | Class 1 (Churn) |
|-----------|---------------------|-------------------|
| Precision | 0.84                | 0.69              |
| Recall    | 0.92                | 0.52              |
| F1-score  | 0.88                | 0.59              |

Overall test accuracy: **~0.81**

## Tech Stack

- **Python**
- **pandas**, **numpy** – data manipulation
- **matplotlib**, **seaborn** – visualization
- **scikit-learn** – preprocessing, modeling, evaluation
- **imbalanced-learn (SMOTE)** – handling class imbalance
- **XGBoost** – gradient boosting model
- **pickle** – model and encoder persistence

## Getting Started


### 1. Create a virtual environment and install dependencies

```bash
python -m venv venv
source venv\Scripts\activate   
pip install -r requirements.txt
```

### 2. Run the notebook

Open the notebook in the `notebooks/` folder to explore the data, EDA, preprocessing, and model training steps:

```bash
jupyter notebook notebooks/Customer_Churn_Prediction_Using_ML.ipynb
```

### 3. Run the app

```bash
streamlit run app/app.py
```

> Update the command above if your app uses a different framework or entry-point filename.

## Future Improvements

- Experiment with additional models (e.g., LightGBM, CatBoost)
- Improve recall for the churn class through further tuning or threshold adjustment
- Add feature importance analysis and explainability (e.g., SHAP)
- Containerize the app with Docker for easier deployment


## 👤 Author

**Shubham Sharma** 
*Aspiring Data Analyst | Python · SQL · Power BI*
<br>
📧 Email: sharmashubham7204@gmail.com
<br>
🔗 <a href="http://www.linkedin.com/in/shubham-sharma-84679a28a/" rel="nofollow">LinkedIn</a>

<div align="center">
  <sub>⭐ If you found this helpful, please give the repo a star — it means a lot!</sub>
</div>

