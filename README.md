# Customer Churn Prediction Dashboard

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-orange)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-green)
![Streamlit](https://img.shields.io/badge/App-Streamlit-red)
![Status](https://img.shields.io/badge/Status-Portfolio%20Ready-brightgreen)


An end-to-end machine learning project that predicts which telecom or SaaS customers are likely to churn and presents the results through an interactive Streamlit dashboard for business stakeholders.

This project is designed as a recruiter-facing AIML portfolio project. It demonstrates data cleaning, exploratory analysis, model training, recall-focused evaluation, explainability, batch scoring, and dashboard deployment.

---
<img width="1365" height="642" alt="Screenshot 2026-07-02 102625" src="https://github.com/user-attachments/assets/0d1b297b-d0ff-448b-b22c-e4460573006a" />
## 1. Executive Summary

Customer churn is one of the most important business problems for subscription-based companies. Acquiring a new customer is often more expensive than retaining an existing one, so companies need a reliable way to identify customers who are at risk of leaving.

This project uses the IBM Telco Customer Churn dataset to build a machine learning system that:

- Predicts churn probability for each customer.
- Segments customers into Low, Medium, and High Risk groups.
- Provides business-friendly retention recommendations.
- Supports both single-customer prediction and batch CSV scoring.
- Explains model behavior using feature importance.

The final model uses **XGBoost** and is optimized for **high recall**, because in churn prediction, missing a high-risk customer can be more costly than sending a retention offer to a customer who may not churn.

---

## 2. Problem Statement

Telecom and SaaS companies lose revenue when customers cancel their subscriptions. Customer-success teams need a proactive system that can identify churn risk before customers leave.

### Business Question

> Can we predict which customers are most likely to churn and provide actionable retention recommendations?

### Machine Learning Task

This is a **binary classification problem**:

| Target | Meaning |
|---|---|
| 0 | Customer will not churn |
| 1 | Customer will churn |

---

## 3. Real-World Use Case

A customer-success manager can use this dashboard to:

1. Upload a list of active customers.
2. View churn probability for each customer.
3. Filter high-risk customers.
4. Prioritize retention calls, offers, support follow-ups, or loyalty campaigns.

Example business action:

| Risk Segment | Suggested Action |
|---|---|
| Low Risk | Continue normal engagement |
| Medium Risk | Send engagement campaign and monitor service usage |
| High Risk | Assign customer success agent and offer personalized retention plan |

---

## 4. Key Features

- End-to-end data preprocessing pipeline.
- Logistic Regression baseline model.
- XGBoost final model.
- Recall-focused threshold optimization.
- Single-customer churn prediction form.
- Batch CSV upload and scoring.
- Churn probability and risk segmentation.
- Business retention recommendation engine.
- Feature importance visualization.
- Clean modular codebase.
- Pytest-based testing.
- GitHub-ready README with architecture and algorithm explanation.

---

## 5. Tech Stack

| Layer | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Visualization | Plotly, Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Model Persistence | Joblib |
| Testing | Pytest |
| Version Control | Git, GitHub |
| Deployment Option | Streamlit Community Cloud |

---

## 6. Dataset

This project uses the **IBM Telco Customer Churn dataset**.

### Direct CSV Download

```text
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```

### Kaggle Dataset Page

```text
https://www.kaggle.com/datasets/blastchar/telco-customer-churn
```

### Dataset Columns

| Column Group | Examples |
|---|---|
| Customer ID | customerID |
| Demographics | gender, SeniorCitizen, Partner, Dependents |
| Account Information | tenure, Contract, PaymentMethod, PaperlessBilling |
| Services | PhoneService, InternetService, TechSupport, StreamingTV |
| Charges | MonthlyCharges, TotalCharges |
| Target | Churn |

---

## 7. System Architecture

### GitHub Mermaid Architecture

```mermaid
flowchart LR
    A[IBM Telco Churn CSV] --> B[Data Cleaning]
    B --> C[Feature Engineering]
    C --> D[Preprocessing Pipeline]
    D --> E[Model Training]
    E --> F[XGBoost Churn Model]
    F --> G[Decision Threshold Optimized for Recall]
    G --> H[Streamlit Dashboard]
    H --> I[Single Customer Prediction]
    H --> J[Batch CSV Scoring]
    H --> K[Business Retention Recommendation]
```

### Image-Style Architecture

The image-style architecture diagram is available in:

```text
assets/architecture.png
```

![Architecture Diagram](assets/architecture.png)

---

## 8. Machine Learning Pipeline

```mermaid
flowchart TD
    A[Raw Customer Data] --> B[Schema Validation]
    B --> C[Clean TotalCharges]
    C --> D[Encode Churn Target]
    D --> E[Train-Test Split]
    E --> F[Preprocessing]
    F --> G[Logistic Regression Baseline]
    F --> H[XGBoost Final Model]
    H --> I[Threshold Selection]
    I --> J[Evaluation]
    J --> K[Saved Model Artifacts]
    K --> L[Streamlit Dashboard]
```

---

## 9. Algorithm Explanation

### Why XGBoost?

XGBoost is a gradient boosting algorithm that builds many small decision trees sequentially. Each new tree tries to correct the mistakes made by previous trees.

For churn prediction, this is useful because churn behavior is usually not controlled by one feature alone. It can depend on a combination of factors such as contract type, tenure, monthly charges, internet service, technical support, and payment method.

### Simple Explanation for Non-Technical Readers

Imagine a customer-success team asking a sequence of questions:

1. Is the customer on a month-to-month contract?
2. Is the monthly charge high?
3. Has the customer been with the company for only a short time?
4. Does the customer lack tech support?
5. Is the payment method electronic check?

A single question may not be enough to predict churn. XGBoost combines many small decision rules and converts them into a final churn probability.

### Technical Explanation

XGBoost trains an ensemble of decision trees. Each tree is trained to reduce the remaining prediction error from the previous trees. The final prediction is the sum of outputs from all trees, converted into a probability.

At a high level:

```text
Final Prediction = Tree 1 + Tree 2 + Tree 3 + ... + Tree N
```

For binary classification, the final score is transformed into a probability between 0 and 1.

---

## 10. Algorithm Flow

```mermaid
flowchart TD
    A[Customer Data] --> B[Clean TotalCharges and Encode Target]
    B --> C[Split Train and Test Data]
    C --> D[Impute Missing Values]
    D --> E[Scale Numeric Features]
    E --> F[One-Hot Encode Categorical Features]
    F --> G[Train Logistic Regression Baseline]
    F --> H[Train XGBoost Final Model]
    H --> I[Generate Churn Probability]
    I --> J{Probability >= Threshold?}
    J -->|Yes| K[Predict Churn]
    J -->|No| L[Predict Not Churn]
    K --> M[High / Medium / Low Risk Label]
    L --> M
    M --> N[Retention Action Recommendation]
```

---

## 11. Algorithm Animation Storyboard

This project includes an animation concept that can be converted into a GIF for the README later.

### Frame 1: Customer Enters the System

```text
Customer Profile
- Tenure: 6 months
- Contract: Month-to-month
- Monthly Charges: High
- Tech Support: No
```

### Frame 2: Data Preprocessing

```text
Raw Data --> Clean Data --> Encoded Features
```

Categorical values such as `Contract = Month-to-month` are converted into numerical signals using one-hot encoding.

### Frame 3: XGBoost Decision Trees Vote

```text
Tree 1: High risk
Tree 2: Medium risk
Tree 3: High risk
Tree 4: High risk
```

The model combines the output of all trees.

### Frame 4: Churn Probability Generated

```text
Churn Probability = 0.78
```

### Frame 5: Business Action

```text
Risk Label: High Risk
Action: Assign retention agent + personalized offer
```

### GIF Creation Idea

A future GIF can be created using Python, Canva, or Figma with these scenes:

```text
Customer Data Card -> Preprocessing Pipeline -> XGBoost Trees -> Risk Score -> Retention Action
```

---

## 12. Project Folder Structure

```text
customer-churn-prediction-dashboard/
│
├── app/
│   └── streamlit_app.py
│
├── assets/
│   ├── architecture.png
│   ├── architecture.mmd
│   └── churn_algorithm_flow.mmd
│
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   ├── processed/
│   │   └── .gitkeep
│   └── sample_customers.csv
│
├── models/
│   └── .gitkeep
│
├── notebooks/
│   └── 01_churn_eda_modeling.ipynb
│
├── reports/
│   └── .gitkeep
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── evaluate_model.py
│   ├── predict.py
│   └── train_model.py
│
├── tests/
│   ├── test_data_preprocessing.py
│   ├── test_evaluate_model.py
│   └── test_predict.py
│
├── .github/
│   └── workflows/
│       └── tests.yml
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml
└── requirements.txt
```

---

## 13. How to Run This Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/customer-churn-prediction-dashboard.git
cd customer-churn-prediction-dashboard
```

### Step 2: Create Virtual Environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Mac/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download and Prepare Dataset

The training script automatically downloads the dataset if it is not available.

You can also manually place the file here:

```text
data/raw/Telco-Customer-Churn.csv
```

### Step 5: Train the Model

```bash
python -m src.train_model
```

This creates:

```text
models/churn_model.pkl
models/preprocessor.pkl
models/model_metadata.json
reports/metrics.json
reports/feature_importance.csv
```

### Step 6: Run the Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
```

---

## 14. Testing

Run unit tests using:

```bash
pytest
```

The tests validate:

- Dataset schema validation.
- Data cleaning logic.
- Target encoding.
- Threshold selection.
- Risk bucket generation.
- Business recommendation output.

---

## 15. Model Evaluation

This project compares:

1. Logistic Regression baseline.
2. XGBoost final model.

Key metrics generated after training:

| Metric | Purpose |
|---|---|
| Accuracy | Overall correctness |
| Precision | How many predicted churners actually churned |
| Recall | How many actual churners were captured |
| F1-score | Balance between precision and recall |
| ROC-AUC | Model ranking quality |

### Why Recall Matters Most

In churn prediction, recall is important because the business wants to catch as many likely churners as possible before they leave.

A false negative means:

```text
The customer was likely to churn, but the model failed to flag them.
```

That can result in lost revenue.

A false positive means:

```text
The model flagged a customer as risky, but they may not actually churn.
```

That may only lead to an extra retention message or offer.

So this project optimizes the decision threshold with recall as the priority.

---

## 16. Dashboard Pages

### 1. Overview

- Total customers.
- Churn rate.
- XGBoost recall.
- ROC-AUC.
- Churn distribution chart.
- Tenure distribution chart.

### 2. Single Prediction

Allows manual input of customer details and returns:

- Churn probability.
- Risk segment.
- Model threshold.
- Recommended retention action.

### 3. Batch Scoring

Allows CSV upload and returns:

- Churn probability for every customer.
- Predicted churn label.
- Risk segment.
- Recommended business action.
- Downloadable scored CSV.

### 4. Explainability

Shows top model features influencing churn prediction.

---

## 17. Example Prediction Output

```json
{
  "churn_probability": 0.78,
  "churn_prediction": 1,
  "risk_label": "High Risk",
  "decision_threshold": 0.42,
  "recommendation": "Immediate retention action recommended: assign a customer success agent, offer a personalized discount, and review service issues."
}
```

---

## 18. Business Impact

This system helps a company:

- Identify high-risk customers early.
- Reduce revenue loss from churn.
- Prioritize customer-success team workload.
- Create targeted retention campaigns.
- Convert raw customer data into actionable business decisions.

---

## 19. Beginner to Advanced Learning Path Demonstrated

| Level | What This Project Shows |
|---|---|
| Beginner | Data cleaning, EDA, basic classification |
| Intermediate | Feature engineering, model evaluation, XGBoost |
| Advanced | Threshold optimization, dashboard, batch scoring, explainability, testing |

---

## 20. Future Enhancements

- Add SHAP explainability for individual predictions.
- Add MLflow experiment tracking.
- Add FastAPI prediction endpoint.
- Add Docker containerization.
- Add CI/CD using GitHub Actions.
- Deploy on Streamlit Community Cloud.
- Add database integration for real customer records.
- Add model drift monitoring.

---

## 21. Deployment Plan

### Streamlit Community Cloud

1. Push the project to GitHub.
2. Go to Streamlit Community Cloud.
3. Connect your GitHub repository.
4. Select:

```text
app/streamlit_app.py
```

5. Add requirements file:

```text
requirements.txt
```

6. Deploy.

Important: before deployment, run the training script locally and decide whether to commit the model artifacts or retrain during deployment. For a portfolio demo, committing small model artifacts is acceptable if file size stays reasonable.

---

## 22. Resume Bullets

Use these on your resume:

```text
Built an end-to-end customer churn prediction dashboard using Python, Scikit-learn, XGBoost, and Streamlit to identify high-risk telecom customers and support retention planning.
```

```text
Developed a recall-optimized XGBoost classification pipeline with automated preprocessing, threshold tuning, batch scoring, and feature-importance reporting for business stakeholders.
```

```text
Designed and tested a modular ML codebase with reusable preprocessing, training, prediction, and evaluation components, improving maintainability and deployment readiness.
```

After training, update the resume line with your actual metric:

```text
Built and deployed a churn prediction model with XX% recall, served through an interactive Streamlit dashboard for business stakeholders.
```

---

## 23. LinkedIn Post Caption

```text
I built a Customer Churn Prediction Dashboard using Python, XGBoost, Scikit-learn, and Streamlit.

The project predicts which telecom customers are likely to churn and converts model outputs into business-friendly risk segments: Low Risk, Medium Risk, and High Risk.

Key highlights:
- End-to-end ML pipeline
- Logistic Regression baseline
- XGBoost final model
- Recall-focused threshold optimization
- Single-customer prediction
- Batch CSV scoring
- Feature importance explainability
- Streamlit dashboard for business users

This project helped me understand how machine learning can move beyond model building and become a practical decision-support tool for customer retention teams.
```

---

## 24. Author

**DARSHAN PAAPANI**  
AIML Engineer | Data Science | Machine Learning | Streamlit Dashboards

---

## 25. Disclaimer

This project is for learning and portfolio demonstration. The dataset is fictional/sample data and should not be used for real customer decisions without additional validation, governance, and monitoring.
