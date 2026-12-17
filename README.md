# Customer Segmentation

A customer segmentation application built using RFM (Recency, Frequency, Monetary) features and a trained K-Means clustering model.

## Project results

- Original transaction rows: 541,909
- Cleaned transaction rows: 392,692
- Customer profiles: 4,338
- Number of clusters: 2
- Silhouette Score: 0.4328
- Davies-Bouldin Index: 0.8925
- Calinski-Harabasz Score: 4367.32

## Customer segments

- **Cluster 0 — Low-Value / Less Active Customers:** 2,672 customers (61.60%).
- **Cluster 1 — High-Value / Active Customers:** 1,666 customers (38.40%).

These names are interpretations of the observed RFM profiles, not labels learned by K-Means.

## Files

- `app.py`: Streamlit dashboard and prediction interface.
- `kmeans_model.pkl`: trained K-Means model.
- `scaler.pkl`: fitted StandardScaler.
- `preprocessing_info.json`: feature order and preprocessing description.
- `customer_segments.csv`: customer-level cluster assignments.
- `cluster_profiles.csv`: summary of the cluster profiles.
- `requirements.txt`: Python dependencies.

## Run locally

Use Python 3.10 or 3.11 if possible. The saved scikit-learn objects were created with scikit-learn 1.6.1, so keep that version to avoid model-persistence compatibility warnings.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the app:

```bash
streamlit run app.py
```

## Prediction preprocessing

The app applies the same transformations used during training, in this exact feature order:

1. Recency
2. Frequency
3. Monetary
4. `numpy.log1p`
5. The saved `StandardScaler`
6. The saved K-Means model's `predict` method

Do not change the feature order or omit the log transformation.

## Important note

This is an educational segmentation model trained on the historical Online Retail dataset. Predictions describe similarity to the clusters learned from that dataset; they are not guarantees about future customer behavior.

## 🚀 Live Dashboard

You can explore the interactive Customer Segmentation Dashboard here:

👉 [Open Customer Segmentation Dashboard](https://customer-segmentation-d3cp98f7eqwsxgyuwvuqnf.streamlit.app/)
