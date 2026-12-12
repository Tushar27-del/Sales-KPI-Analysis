import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os


def run_kmeans(df, compute_metrics=False, max_customers=None):
    # Defensive: ensure amount is numeric (supports nulls, negatives, and mixed str/float)
    from model.__amount_normalization__ import normalize_amount_series

    if df is None or df.empty:
        return []

    working = df.copy()
    if 'amount' not in working.columns or 'customer_name' not in working.columns:
        return []

    working['amount'] = normalize_amount_series(working['amount']).astype(float)


    """Run K-Means clustering on customer data.

    Returns a list of per-customer records and saves `static/cluster_plot.png`.

    Parameters
    - compute_metrics: computes silhouette/davies/calinski and prints them. Expensive.
      Default: False (faster ML Insights page).
    - max_customers: if provided, only the top-N customers (by total_amount) are used
      for scatter payload (and for returned table rows). Default: None (no cap).
    """

    # Aggregate per customer: total amount and frequency
    # NOTE: ensure amount is numeric BEFORE groupby(sum) to avoid
    # pandas trying to sum strings like "$1,200".
    if not pd.api.types.is_numeric_dtype(working['amount']):
        # Defensive; normalize_amount_series already returns float, but keep this guard.
        working['amount'] = normalize_amount_series(working['amount']).astype(float)

    customer_df = working.groupby('customer_name').agg(
        total_amount=('amount', 'sum'),
        frequency=('amount', 'count')
    ).reset_index()


    # Handle empty / tiny datasets gracefully
    if customer_df.empty:
        return []
    if len(customer_df) < 3:
        # Not enough customers for 3 clusters; still return a single-pass result.
        # Keep the UI stable.
        customer_df['total_amount'] = customer_df['total_amount'].astype(float)
        customer_df['frequency'] = customer_df['frequency'].astype(int)
        customer_df['segment'] = 'Medium Value'
        return customer_df[['customer_name', 'total_amount', 'frequency', 'segment']].to_dict(
            orient='records'
        )

    features = customer_df[['total_amount', 'frequency']]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    # K-Means with 3 clusters
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    customer_df['cluster'] = kmeans.fit_predict(scaled)

    # Optional clustering quality metrics (expensive)
    silhouette = None
    davies_bouldin = None
    calinski = None
    inertia = None

    if compute_metrics:
        silhouette = silhouette_score(scaled, customer_df['cluster'])
        davies_bouldin = davies_bouldin_score(scaled, customer_df['cluster'])
        calinski = calinski_harabasz_score(scaled, customer_df['cluster'])
        inertia = kmeans.inertia_

        print("\n" + "=" * 60)
        print("K-MEANS CLUSTERING EVALUATION METRICS")
        print("=" * 60)
        print(f"Silhouette Score:        {silhouette:.4f}  (Range: -1 to 1, Higher is better)")
        print(f"Davies-Bouldin Index:    {davies_bouldin:.4f}  (Lower is better)")
        print(f"Calinski-Harabasz Score: {calinski:.2f}  (Higher is better)")
        print(f"Inertia (Within-cluster): {inertia:.2f}  (Lower is better)")
        print("=" * 60)
        print("\nInterpretation:")
        if silhouette > 0.5:
            print("✓ Excellent clustering - clusters are well separated")
        elif silhouette > 0.3:
            print("✓ Good clustering - reasonable cluster separation")
        else:
            print("⚠ Fair clustering - clusters may overlap")
        print("=" * 60 + "\n")

    # Map clusters to labels based on mean total_amount
    cluster_means = customer_df.groupby('cluster')['total_amount'].mean().sort_values()
    label_map = {
        cluster_means.index[0]: 'Low Value',
        cluster_means.index[1]: 'Medium Value',
        cluster_means.index[2]: 'High Value',
    }
    customer_df['segment'] = customer_df['cluster'].map(label_map)

    # Optionally cap rows returned + used for scatter (UI speed)
    if max_customers is not None:
        customer_df = customer_df.sort_values('total_amount', ascending=False).head(int(max_customers))

    # Save scatter plot
    colors = {'High Value': '#e74c3c', 'Medium Value': '#f39c12', 'Low Value': '#2ecc71'}
    fig, ax = plt.subplots(figsize=(8, 5))
    for seg, grp in customer_df.groupby('segment'):
        ax.scatter(
            grp['frequency'],
            grp['total_amount'],
            label=seg,
            color=colors.get(seg, '#999999'),
            alpha=0.8,
            s=80,
        )

    ax.set_xlabel('Purchase Frequency')
    ax.set_ylabel('Total Purchase Amount')
    title_suffix = f" | Silhouette Score: {silhouette:.3f}" if silhouette is not None else ""
    ax.set_title(f'Customer Segmentation (K-Means){title_suffix}')
    ax.legend()
    plt.tight_layout()

    plot_path = os.path.join('static', 'cluster_plot.png')
    plt.savefig(plot_path)
    plt.close()

    return customer_df[['customer_name', 'total_amount', 'frequency', 'segment']].to_dict(orient='records')

