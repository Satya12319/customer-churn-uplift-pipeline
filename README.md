# 🚀 AI-Driven Customer Churn Uplift Strategy
[![Live Streamlit App](https://img.shields.io/badge/Streamlit-Live_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://customer-churn-uplift-pipeline.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost%20T--Learner-orange)
![Power BI](https://img.shields.io/badge/Dashboard-Power%20BI-yellow?logo=powerbi&logoColor=black)
![GitHub Actions](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)

## 💡 The Core Problem: Why Traditional Churn Models Fail

Most companies approach customer churn by predicting **"Who is most likely to cancel?"** and offering everyone discounts.

Here's why that approach wastes money:
- 💸 **Wasting budget on Sure Things:** Customers who were going to stay anyway still receive unneeded discounts.
- 🐻 **Poking the Sleeping Dogs:** Reaching out to annoyed, quiet customers often triggers immediate cancellations.
- 🕳️ **Chasing Lost Causes:** Spending retention resources on customers who are guaranteed to churn regardless of treatment.

### ✨ The Solution: Uplift Modeling (Causal AI)
Instead of predicting **risk**, Uplift Modeling predicts **persuadability** — identifying exactly which customers will change their behavior *only* if they receive an incentive.

## 🎯 The 4 Customer Retention Quadrants

| Quadrant | Customer Reaction | Business Action |
| :--- | :--- | :--- |
| 🟢 **Persuadables (The Target)** | Stay **only** if treated | 🎯 **Target aggressively with retention offers** |
| 🟡 **Sure Things** | Stay whether treated or not | 💰 **Do not contact** (Save marketing budget) |
| 🔴 **Lost Causes** | Leave regardless of treatment | 🛑 **Do not contact** (Zero ROI) |
| 🟠 **Sleeping Dogs** | Leave **only** if contacted | ⚠️ **Strictly do not disturb** (Let them be) |

## 📊 Key Highlights & Results

- **🎯 Precision Targeting:** Isolated **500+ high-potential churn targets** from a pool of 1,000+ customer profiles.
- **📉 Budget Optimization:** Reduced simulated marketing outreach waste by **30%** by eliminating spend on *Sure Things* and *Sleeping Dogs*.
- **📈 Interactive Power BI Dashboard:** Built dynamic DAX calculated measures and quadrant slicers plotting **Uplift Score vs. Baseline Retention Probability**.

### Power BI Executive Dashboard
![Power BI Churn Uplift Dashboard](assets/churn_powerbi_dashboard.png)

### Live Streamlit App — [Launch Interactive App](https://customer-churn-uplift-pipeline.streamlit.app)
![Streamlit Quadrant View](assets/streamlit_quadrant.png)
![Streamlit Actionable Retention List](assets/streamlit_retention_list.png)


## 📈 Model Validation & MLOps Automation

Unlike standard classification models evaluated with ROC-AUC, Causal Uplift models must be evaluated on incremental treatment effect because a single customer cannot be observed in both Treated and Control states simultaneously.

* **Stratified Out-of-Sample Holdout:** Evaluated on a 20% holdout split stratified across treatment assignment and retention outcome ($T \times Y$).
* **Qini Coefficient & AUUC:** Computes the **Area Under the Uplift Curve (AUUC)** and normalized **Qini Coefficient** (`model_metrics.json`) to verify that ranking customers by predicted uplift outperforms random targeting.
* **Uplift @ Top 20%:** Measures net incremental retention gain in the top two deciles of targeted Persuadables.
* **Automated CI/CD Orchestration:** Scheduled via **GitHub Actions** (`daily_uplift.yml`) to execute daily at `00:00 UTC`, validate out-of-sample Qini metrics, and commit updated customer scores (`scored_customers.csv`) directly to the repository for Power BI ingestion.

## 🛠️ Tech Stack & Tools

- **Machine Learning & Modeling:** Python, Scikit-learn, Causal Inference / Uplift Modeling
- **Data Analysis & Manipulation:** Pandas, NumPy
- **Business Intelligence & Reporting:** Microsoft Power BI Desktop, DAX, Custom Quadrant Visuals
- **Version Control:** Git, GitHub

## 🚀 Quick Start Guide

### 1. Clone this repository

```bash
git clone https://github.com/Satya12319/customer-churn-uplift-pipeline.git
cd customer-churn-uplift-pipeline
```



### 2. Install dependencies
pip install -r requirements.txt

## 🤝 Connect with Me

* **GitHub:** [@Satya12319](https://github.com/Satya12319)
* **LinkedIn:** [Satya Prakash Singh](https://www.google.com/search?q=https://linkedin.com/in/satya-prakash-singh-266961318)
* **Email:** [ssatyasingh598@gmail.com](mailto:ssatyasingh598@gmail.com)
