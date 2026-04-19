import streamlit as st
import pandas as pd

st.title("💰 Personal Finance Dashboard")


user_monthly_summary = pd.read_parquet("data/gold/user_monthly_summary/")
category_spending = pd.read_parquet("data/gold/category_spending/")
fraud_by_month = pd.read_parquet("data/gold/fraud_by_month/")
user_behavior_features = pd.read_parquet("data/gold/user_behavior_features/")
monthly_spending = pd.read_parquet("data/gold/monthly_spending/")


st.sidebar.header("Filters")

user_ids = sorted(user_monthly_summary["user_id"].dropna().unique().tolist())
selected_user = st.sidebar.selectbox("Select User ID", ["All Users"] + user_ids)

selected_year = st.sidebar.selectbox(
    "Select Year",
    ["All Years"] + sorted(user_monthly_summary["year"].dropna().unique().tolist())
)


# -----------------------------
# Filter data
# -----------------------------
filtered_user_summary = user_monthly_summary.copy()
filtered_behavior = user_behavior_features.copy()

if selected_user != "All Users":
    filtered_user_summary = filtered_user_summary[
        filtered_user_summary["user_id"] == selected_user
    ]
    filtered_behavior = filtered_behavior[
        filtered_behavior["user_id"] == selected_user
    ]

if selected_year != "All Years":
    filtered_user_summary = filtered_user_summary[
        filtered_user_summary["year"] == selected_year
    ]
    filtered_behavior = filtered_behavior[
        filtered_behavior["year"] == selected_year
    ]


col1, col2, col3, col4 = st.columns(4)

total_spent = filtered_user_summary["total_spent"].sum()
total_transactions = filtered_user_summary["transaction_count"].sum()
fraud_count = filtered_user_summary["fraud_count"].sum()
avg_spend = filtered_user_summary["average_transaction_amount"].mean()

col1.metric("Total Spent", f"${total_spent:,.2f}")
col2.metric("Total Transactions", f"{int(total_transactions):,}")
col3.metric("Fraud Count", f"{int(fraud_count):,}")
col4.metric("Avg Transaction Amount", f"${avg_spend:,.2f}" if pd.notna(avg_spend) else "$0.00")

st.divider()

# -----------------------------
# Monthly spending trend
# -----------------------------
st.subheader("Monthly Spending Trend")

trend_df = monthly_spending.copy()

if selected_year != "All Years":
    trend_df = trend_df[trend_df["year"] == selected_year]

trend_df = trend_df.sort_values(["year", "month"])
trend_df["year_month"] = trend_df["year"].astype(str) + "-" + trend_df["month"].astype(str).str.zfill(2)

trend_df_plot = trend_df.set_index("year_month")[["total_spent"]]

st.line_chart(trend_df_plot)

# -----------------------------
# Category spending
# -----------------------------
st.subheader("Category Spending")

cat_df = category_spending.sort_values("total_spent", ascending=False).copy()
cat_df = cat_df.set_index("category")

st.bar_chart(cat_df["total_spent"])

# -----------------------------
# Fraud by month
# -----------------------------
st.subheader("Fraud by Month")

fraud_df = fraud_by_month.copy()

if selected_year != "All Years":
    fraud_df = fraud_df[fraud_df["year"] == selected_year]

fraud_df = fraud_df.sort_values(["year", "month"])
fraud_df["year_month"] = fraud_df["year"].astype(str) + "-" + fraud_df["month"].astype(str).str.zfill(2)

st.bar_chart(fraud_df.set_index("year_month")[["fraud_count"]])

# -----------------------------
# User behavior features
# -----------------------------
st.subheader("User Behavior Features")

if len(filtered_behavior) > 0:
    st.dataframe(filtered_behavior, use_container_width=True)
else:
    st.info("No data available for the selected filter.")

import requests

st.subheader("AI Insights")

# Build a compact summary for the model
summary_prompt = f"""
You are a helpful finance analyst. 

Here is the user's finance summary:
- Total spending: ${total_spent:,.2f}
- Total transactions: {int(total_transactions):,}
- Fraud count: {int(fraud_count):,}
- Average transaction amount: ${avg_spend:,.2f}

Write 3 short bullet points:
1. spending insight
2. fraud insight
3. one recommendation
"""

if st.button("Generate AI Summary"):
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3",
                "prompt": summary_prompt,
                "stream": False
            },
            timeout=120
        )
        response.raise_for_status()
        result = response.json()
        st.write(result["response"])
    except Exception as e:
        st.error(f"Ollama error: {e}")