# SWE485-Project-Group1
# Credit Card Default Prediction

## Group 1 Members
* Retaj Alshaiban | 445202193
* Salma Alfehaid | 445204629
* Joud Alkahtani | 444200478
* Layan Alshamer | 445201538
* Judi Abdelrahman | 444204721
* Hayfa Alruwaita | 444200468
* Raghad Abomahmoud | 444204736
## Project Motivation

Credit card default can cause financial losses for banks. Predicting which clients are likely to default can help financial institutions assess credit risk, make informed lending decisions, and reduce potential losses.

In this project, we use machine learning to predict whether a client will default on their credit card payment next month.

## Dataset

We use the Default of Credit Card Clients dataset from Kaggle. It contains information about 30,000 clients in Taiwan, including credit limits, demographic information, repayment status, bill amounts, and previous payments. This makes it suitable for our problem, as it is a real, structured dataset with features directly related to credit risk and a binary target for default prediction.

Dataset source: https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset

## Project Goal

The goal of this project is to build an executive decision-support system for credit card default risk. Phase 1 explores and preprocesses the data and trains supervised models to predict default. Phase 2 segments clients with clustering, uses Generative AI to turn model results into decision memos, and brings everything together in an interactive executive dashboard.


## How to Run

The notebooks read files using paths relative to the repository root
(e.g., `Dataset/preprocessed_data.csv`). To re-run them, clone the repository
and open the notebooks from the root folder. All outputs are already saved
in the notebooks, so they can be reviewed on GitHub without running them.

## Executive Decision-Making Interface & Dashboard Setup

**Live dashboard:** [Credit Risk Executive Dashboard](https://swe485-project-group1-9n2ngeowm3uh6cvakevnzg.streamlit.app/)

The dashboard is built with **Streamlit** and brings the whole project together in one interface:

| Project part | What the dashboard uses |
|---|---|
| Phase 1 – Supervised Learning | Random Forest (`Supervised_Learning/models/rf_model.joblib`) for default predictions |
| Phase 2 – Unsupervised Learning | K-Means model and segment profiles (`Unsupervised_Learning/clustering_results/`) |
| Phase 2 – Generative AI | Gemini decision memos (prompt PT-02) from `Generative_AI/dashboard_ai_outputs.json` |

### Run locally
From the repository root:
```bash
pip install -r Dashboard/requirements.txt
streamlit run Dashboard/app.py
```

Live AI memos are optional. To enable them, add a Gemini API key to `.streamlit/secrets.toml` (`GEMINI_API_KEY = "..."`) or to the app's secrets on Streamlit Community Cloud. The key is never committed to the repository. Without a key, the dashboard still works and shows the pre-generated memos.

## Visual Analytics Integration

The dashboard has four sections:

1. **Portfolio Overview – executive KPI summaries:** number of clients, clients flagged as likely to default, average default probability, actual default rate and credit limit at risk. Interactive filters (segment, risk level, probability range) update all KPIs and charts. All numbers use the 6,000 test clients the model never saw during training.
2. **Customer Segments – cluster segmentation:** profile, size, default rate and recommended action for each K-Means segment, a PCA projection of the clusters, a heatmap of cluster centers, the K-Means vs. GMM comparison and model performance per segment.
3. **Scenario Analysis – scenario sliders and confidence metrics:** start from any client, change the credit limit, bill, payment and monthly repayment status with sliders, and instantly see:
   - the new default probability compared with the original
   - the model confidence (share of the 100 trees that agree)
   - the recommended action from the decision policy
   - the assigned segment
   - a key driver chart showing how much each factor moves this client's risk compared with a typical client

   An optional button generates a live Gemini memo (PT-02) for the scenario.
4. **AI Insights – GenAI strategic explanations:** the Gemini decision memos (PT-02, the selected template) with evidence, uncertainty, next steps and a human-review flag, plus the PT-01 executive briefing for comparison.
