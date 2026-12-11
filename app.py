import json
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Uplift Dashboard", layout="wide")
st.title("AI-Driven Customer Retention Strategy")
st.caption("Live Uplift Modeling Dashboard | Powered by XGBoost T-Learner & GitHub Actions")

# Load scored data
df = pd.read_csv("scored_customers.csv")

# Detect columns flexibly
num_cols = df.select_dtypes("number").columns.tolist()
uplift_col = next((c for c in df.columns if "uplift" in c.lower()), num_cols[-1])
base_col = next(
    (c for c in df.columns if any(k in c.lower() for k in ["baseline", "control", "prob", "retention"]) and c != uplift_col),
    num_cols[0]
)
seg_col = next((c for c in df.columns if any(k in c.lower() for k in ["quadrant", "segment", "group", "category"])), None)
ticket_col = next((c for c in df.columns if "ticket" in c.lower()), None)

# Auto-assign 4 Retention Quadrants if not already present in CSV
if seg_col is None:
    def assign_quadrant(row):
        u = row[uplift_col]
        b = row[base_col]
        if u > 0 and b < 0.5:
            return "Persuadables (Target)"
        elif u > 0 and b >= 0.5:
            return "Sure Things"
        elif u <= 0 and b < 0.5:
            return "Lost Causes"
        else:
            return "Sleeping Dogs"
    df["Quadrant"] = df.apply(assign_quadrant, axis=1)
    seg_col = "Quadrant"

# Load metrics if available
metrics = {}
try:
    with open("model_metrics.json") as f:
        metrics = json.load(f)
except Exception:
    pass

# Sidebar Filters
st.sidebar.header("Target Filters")
filtered_df = df.copy()

segments = ["All"] + sorted(filtered_df[seg_col].dropna().unique().tolist())
selected_seg = st.sidebar.selectbox("Customer Quadrant", segments)
if selected_seg != "All":
    filtered_df = filtered_df[filtered_df[seg_col] == selected_seg]

if ticket_col and pd.api.types.is_numeric_dtype(filtered_df[ticket_col]):
    min_t, max_t = int(filtered_df[ticket_col].min()), int(filtered_df[ticket_col].max())
    if min_t < max_t:
        t_range = st.sidebar.slider("Support Tickets", min_t, max_t, (min_t, max_t))
        filtered_df = filtered_df[filtered_df[ticket_col].between(t_range[0], t_range[1])]

# Top KPI Cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Customers", f"{len(df):,}")

persuadables_df = df[df[seg_col].astype(str).str.contains("persuadable", case=False, na=False)]
c2_label = "Target Persuadables" if selected_seg == "All" else f"{selected_seg.split(' (')[0]} Count"
c2_value = len(persuadables_df) if selected_seg == "All" else len(filtered_df)
c2.metric(c2_label, f"{c2_value:,}")


c3.metric("Avg Uplift Score", f"{filtered_df[uplift_col].mean():.4f}")

auuc_val = next((v for k, v in metrics.items() if any(x in k.lower() for x in ["auuc", "qini"]) and isinstance(v, (int, float))), None)
c4.metric("Model Qini / AUUC", f"{auuc_val:.4f}" if auuc_val is not None else "Active")

st.divider()

# Quadrant Scatter Plot
st.subheader("Uplift Score vs. Baseline Retention (Quadrant View)")
st.scatter_chart(filtered_df, x=base_col, y=uplift_col, color=seg_col, height=420)

# Actionable Customer List & Download
st.subheader("Actionable Customer Retention List")
col_btn1, col_btn2 = st.columns(2)
with col_btn1:
    st.download_button(
        "Download Target Persuadables (CSV)",
        persuadables_df.to_csv(index=False).encode("utf-8"),
        "target_persuadables.csv",
        "text/csv"
    )
with col_btn2:
    st.download_button(
        "Download Current Filtered View (CSV)",
        filtered_df.to_csv(index=False).encode("utf-8"),
        "filtered_customers.csv",
        "text/csv"
    )

st.dataframe(filtered_df.reset_index(drop=True), use_container_width=True)

