# Predictive Maintenance AI
![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red?logo=streamlit)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)
![Status](https://img.shields.io/badge/Status-Completed-success)
### Intelligent Industrial Machine Monitoring & Failure Prediction

An end-to-end **Predictive Maintenance and Explainable AI** solution developed to anticipate industrial machine failures using sensor data and Machine Learning.

Built with **Python, XGBoost, and SHAP**, the project combines model training, performance optimization, failure risk assessment, and interpretable predictions through an interactive **Streamlit dashboard**
(https://raslen-predictive-maintenance-ai.streamlit.app/).

The system provides actionable maintenance insights through sensor monitoring, risk classification, explainable predictions, and automated PDF reporting.

## 📊 Dashboard Preview

![Predictive Maintenance AI Dashboard](assets/dashboard-overview.png)

---
### 📈 Model Performance

**Evaluation Metrics , Confusion Matrix & ROC**

![Model Performance Metrics](assets/model-performance-metrics.png)

**Precision-Recall Curves**

![Model Performance Curves](assets/model-performance-curves.png)
---
## Project Overview

Predictive maintenance aims to anticipate equipment failures before they occur, helping reduce unexpected downtime and improve maintenance planning.

This project implements a complete predictive maintenance pipeline using the **AI4I 2020 Predictive Maintenance Dataset**. Several classification algorithms are evaluated, and an XGBoost model is selected based on validation performance and decision-threshold optimization.
## 🏗️ Technical Architecture

The project follows an end-to-end Machine Learning pipeline, from raw sensor data to real-time predictive maintenance monitoring.

```mermaid
flowchart TD
    A["AI4I 2020 Dataset"] --> B["Data Exploration"]
    B --> C["Data Preprocessing"]
    C --> D["Stratified Train / Validation / Test Split"]
    D --> E["Model Training"]
    E --> F["Model Comparison"]
    F --> G["XGBoost Selection"]
    G --> H["Threshold Optimization"]
    H --> I["Final Model Evaluation"]
    I --> J["Explainable AI - SHAP"]
    J --> K["Streamlit Dashboard"]
    K --> L["Failure Risk Prediction"]
    K --> M["Maintenance Recommendations"]
    K --> N["PDF Reporting"]
```
## Key Features

- **Data Engineering:** Exploratory Data Analysis (EDA), data preprocessing, feature engineering, and stratified dataset splitting.
- **Machine Learning:** Training and comparison of Logistic Regression, Random Forest, and XGBoost.
- **Imbalanced Learning:** Analysis of class imbalance and evaluation using precision, recall, F1-score, and ROC-AUC.
- **Threshold Optimization:** Validation-based decision threshold selection to improve failure detection.
- **Predictive Analytics:** Machine failure probability estimation and Low, Medium, and High risk classification.
- **Explainable AI:** SHAP-based global feature importance and local prediction explanations.
- **Interactive Dashboard:** Streamlit-based industrial machine monitoring and failure risk assessment.
- **Sensor Analytics:** Temperature, rotational speed, torque, and tool wear monitoring with interactive visualizations.
- **Prediction Management:** Prediction history, CSV export, and automated PDF analysis reports.

## ⭐ Project Highlights

| Metric | Test Performance |
|---|---:|
| Accuracy | **97.73%** |
| Precision | **64.41%** |
| Recall | **74.51%** |
| F1-Score | **69.09%** |
| ROC-AUC | **0.962** |
| Average Precision | **0.758** |

**Key achievements:**
- XGBoost selected after comparing three machine learning algorithms.
- Optimized decision threshold of 0.70.
- SHAP-based model interpretability.
- Interactive dashboard with failure risk prediction and maintenance recommendations.

## Dataset

**AI4I 2020 Predictive Maintenance Dataset**

**AI4I 2020 Predictive Maintenance Dataset**

The project uses the AI4I 2020 synthetic dataset, designed to demonstrate predictive maintenance applications in industrial environments.

**Dataset Overview:**
- **Total observations:** 10,000
- **Original features:** 14 columns
- **Target variable:** `Machine failure`
- **Machine types:** L, M, and H

**Operating Parameters:**
- Air temperature (K)
- Process temperature (K)
- Rotational speed (rpm)
- Torque (Nm)
- Tool wear (min)

**Target Class Distribution:**

| Class | Samples | Percentage |
|---|---:|---:|
| Normal operation | 9,661 | 96.61% |
| Machine failure | 339 | 3.39% |

**Data Preparation:**
- Removed identifiers (`UDI`, `Product ID`).
- Excluded failure-related component indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) to prevent target leakage.
- Applied stratified train-validation-test splitting.

**Dataset Limitation:** The AI4I 2020 dataset is synthetic. Model performance on this benchmark does not guarantee equivalent performance in real industrial environments.

## Machine Learning Pipeline


1. Data loading and exploratory data analysis (EDA).
2. Data cleaning and feature selection.
3. Stratified train-validation-test split (70% / 15% / 15%).
4. Numerical feature scaling and categorical encoding.
5. Training of Logistic Regression, Random Forest, and XGBoost models.
6. Model comparison using validation performance.
7. Decision threshold optimization based on validation F1-score.
8. Final evaluation on the independent test set.
9. Model serialization and integration into the Streamlit dashboard.

To prevent target leakage, failure-related component indicators were excluded from the input features.

## Model Performance

The selected model is **XGBoost Classifier**.

| Metric | Test Performance |
|---|---:|
| Accuracy | 97.73% |
| Precision | 64.41% |
| Recall | 74.51% |
| F1-score | 69.09% |
| ROC-AUC | 0.9623 |
| Average Precision | 0.7578 |

The selected decision threshold is **0.70**.

The model achieved a recall of approximately 74.51%, meaning it identified about three-quarters of the actual failure cases in the test set.

## Explainable AI

SHAP (SHapley Additive exPlanations) is integrated to provide model interpretability and explain the predictions generated by the XGBoost classifier.

The Explainable AI module provides:

- **Global Interpretability:** Feature importance analysis to identify the main factors influencing model predictions.
- **Local Interpretability:** SHAP explanations for individual machine failure predictions.
- **Contribution Analysis:** Visualization of positive and negative feature contributions to understand how each input affects the model output.

The most influential features include rotational speed, torque, and tool wear.

SHAP values describe how features contribute to model predictions. They indicate model behavior rather than causal relationships.

## Interactive Dashboard

The Streamlit application provides:

- Machine operating parameter input.
- Failure probability estimation.
- Risk-level assessment.
- Temperature and mechanical sensor monitoring.
- Tool wear analysis.
- Model performance visualization.
- SHAP-based explanations.
- Maintenance recommendations.
- Prediction history.
- CSV export.
- PDF report generation.

## Technologies Used

**Programming Language:** Python 3.12

**Machine Learning:** Scikit-learn, XGBoost

**Explainable AI:** SHAP

**Data Processing:** Pandas, NumPy

**Data Visualization:** Matplotlib, Seaborn, Plotly

**Dashboard Development:** Streamlit

**PDF Reporting:** ReportLab

**Model Persistence:** Joblib

**Version Control:** Git, GitHub

## Project Structure

```text
predictive-maintenance-ai/
│
├── app/
│   ├── streamlit_app.py
│   └── streamlit_app_backup.py
│
├── assets/
│   ├── dashboard-overview.png
│   ├── model-performance-curves.png
│   └── model-performance-metrics.png
│
├── data/
│   ├── raw/
│   │   └── ai4i2020.csv
│   └── processed/
│       ├── X_train.pkl
│       ├── X_val.pkl
│       ├── X_test.pkl
│       ├── y_train.pkl
│       ├── y_val.pkl
│       └── y_test.pkl
│
├── models/
│   ├── best_model.pkl
│   ├── model_config.pkl
│   └── preprocessor.pkl
│
├── notebooks/
│   └── 01_data_exploration.py
│
├── results/
│   ├── correlation_matrix.png
│   ├── failure_distribution.png
│   └── operating_conditions.png
│
├── src/
│   ├── 02_data_preprocessing.py
│   └── 03_model_training.py
│
├── .gitignore
├── requirements.txt
└── README.md
```
## Installation

Clone the repository:

```bash
git clone https://github.com/mohamedraslenchebbi-source/predictive-maintenance-ai.git
cd predictive-maintenance-ai
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Dashboard

Launch the Streamlit application:

```bash
streamlit run app/streamlit_app.py
```

Open the local URL displayed in your terminal (usually `http://localhost:8501`).

**Live Demo:** [Launch the deployed Streamlit Dashboard](https://raslen-predictive-maintenance-ai.streamlit.app/)

## Future Improvements

- **Real Industrial Data Integration:** Validate the model using real-world industrial sensor measurements.
- **Time-Series Modeling:** Explore temporal models such as LSTM and Transformer architectures for predictive failure analysis.
- **Advanced Anomaly Detection:** Investigate unsupervised learning techniques for detecting abnormal machine behavior.
- **Model Monitoring:** Implement data drift detection and continuous model performance evaluation.
- **Production Deployment:** Improve scalability, reliability, and monitoring for production environments.
- **Industrial Integration:** Explore integration with IoT platforms and industrial monitoring systems.

## Project Scope and Limitations

This project demonstrates an end-to-end Machine Learning workflow for predictive maintenance using the AI4I 2020 synthetic benchmark dataset.

**Key limitations:**

- **Synthetic Dataset:** The dataset does not fully represent the complexity and variability of real industrial environments.
- **Class Imbalance:** Machine failure observations represent only a small proportion of the dataset.
- **Generalization:** Model performance on this benchmark does not guarantee equivalent performance on unseen industrial equipment.
- **No Real-Time Integration:** Predictions currently rely on manually entered operating parameters rather than live sensor streams.
- **Threshold Sensitivity:** The selected decision threshold is optimized for this experimental dataset and may require recalibration in practical applications.

The system is intended for educational and technical demonstration purposes. It is not a certified industrial diagnostic tool and must not replace validated maintenance procedures or safety systems.

**Developed as an AI and Machine Learning engineering portfolio project.**
