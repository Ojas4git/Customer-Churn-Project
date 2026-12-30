<div align="center">

# 💡 RetainIQ

**Customer churn prediction with explanations and campaign value**

### [🚀 Open the live app](https://customer-churn-project-aiml.streamlit.app)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

<img src="retainiq-preview.png" alt="RetainIQ overview of churn rates" width="800">

</div>

---

## Features

| Feature | Description |
|---|---|
| Overview | Churn by contract, internet service, payment method and tenure |
| Predict | Risk score, the reasons behind it and changes that might lower it |
| At-risk list | Customers ranked by expected revenue at risk, plus CSV upload |
| Campaign value | Net value of a retention offer under your own assumptions |
| Model | Threshold, confusion matrix, ROC curve and model comparison |

## Method

```mermaid
flowchart LR
    A[Telco data] --> B[Clean, drop ID]
    B --> C[Scale and one-hot encode]
    C --> D[Logistic Regression]
    D --> E[Threshold from cross-validation]
    E --> F[Scores, reasons and value]
```

## Results (held-out test set, 1,409 customers)

| Metric | Value |
|---|---:|
| ROC-AUC | 0.839 |
| Recall | 71% |
| Precision | 54% |
| Decision threshold | 0.33 |

Logistic Regression, Random Forest and Gradient Boosting score within 0.01 ROC-AUC of each other in 5-fold cross-validation. Logistic Regression is used because each prediction can be explained.

## Improvements over the first version

- Removed `customerID` from the inputs (it made up 7,031 of 7,061 columns).
- One pipeline for preprocessing and prediction, so the app and training cannot drift apart.
- All service and payment fields are collected. The first app filled the missing ones with zeros.

## Run locally

```bash
git clone https://github.com/Ojas4git/customer-churn-project.git
cd customer-churn-project
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```text
├── .streamlit/config.toml
├── app.py
├── churn.py
├── customer_churn.ipynb
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── requirements.txt
└── README.md
```

## Limitations

- A sample dataset from a single point in time.
- The model finds associations, not causes.
- Campaign value depends on assumed offer cost and success rate.

## Author

**Ojas Savkar**
[GitHub](https://github.com/Ojas4git)
