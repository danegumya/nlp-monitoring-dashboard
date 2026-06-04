import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px
import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

st.set_page_config(layout="wide")
st.title("NLP Model Auto-Monitoring System")


def load_data(query):
    conn = sqlite3.connect('nlp_advanced.db')
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def calculate_psi(expected, actual, buckets=10):
    breaks = np.linspace(0, 1, buckets + 1)
    expected_percents = np.histogram(expected, bins=breaks)[0] / len(expected)
    actual_percents = np.histogram(actual, bins=breaks)[0] / len(actual)
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)
    psi = np.sum((actual_percents - expected_percents) * np.log(actual_percents / expected_percents))
    return psi


query = """
SELECT r.date, r.true_label, p.pred_label, p.pred_prob, q.text_len, q.word_count, q.uppercase_ratio, q.oov_proxy
FROM reviews r
JOIN predictions p ON r.review_id = p.review_id
JOIN data_quality q ON r.review_id = q.review_id
ORDER BY r.date
"""
data = load_data(query)
data['date'] = pd.to_datetime(data['date'])

tab1, tab2 = st.tabs(["Performance Metrics", "Data Quality"])

with tab1:
    daily_metrics = []
    for d, group in data.groupby(data['date'].dt.date):
        if len(group['true_label'].unique()) > 1:
            y_true = (group['true_label'] == 'TOXIC').astype(int)
            y_pred = (group['pred_label'] == 'TOXIC').astype(int)
            y_prob = group['pred_prob']
            p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
            auc = roc_auc_score(y_true, y_prob)
            daily_metrics.append({'date': d, 'Precision': p, 'Recall': r, 'F1': f1, 'ROC_AUC': auc})

    df_perf = pd.DataFrame(daily_metrics)
    fig_metrics = px.line(df_perf, x='date', y=['Precision', 'Recall', 'F1', 'ROC_AUC'])
    st.plotly_chart(fig_metrics, use_container_width=True)

    fig_prob = px.histogram(data, x="pred_prob", color="pred_label", barmode="overlay", nbins=50)
    st.plotly_chart(fig_prob, use_container_width=True)

with tab2:
    dates = data['date'].dt.date.unique()
    mid_point = dates[len(dates) // 2]

    ref_data = data[data['date'].dt.date < mid_point]
    cur_data = data[data['date'].dt.date >= mid_point]

    psi_value = calculate_psi(ref_data['pred_prob'], cur_data['pred_prob'])
    ks_stat, p_value = ks_2samp(ref_data['pred_prob'], cur_data['pred_prob'])

    c1, c2, c3 = st.columns(3)
    c1.metric("Population Stability Index", round(psi_value, 4))
    c2.metric("KS-test Statistic", round(ks_stat, 4))
    c3.metric("KS-test P-value", round(p_value, 4))

    fig_box_len = px.box(data, x=data['date'].dt.date, y='word_count')
    st.plotly_chart(fig_box_len, use_container_width=True)

    fig_oov = px.line(data.groupby(data['date'].dt.date)['oov_proxy'].mean().reset_index(), x='date', y='oov_proxy')
    st.plotly_chart(fig_oov, use_container_width=True)