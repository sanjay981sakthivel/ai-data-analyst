# ====================================================================
#  AI DATA ANALYST — Marketing Intelligence Tool
#  Natural-language querying of marketing datasets with auto-computed
#  KPIs and AI-driven insights using Azure OpenAI.
#
#  Author: Sanjay Sakthivel
#  Stack: Python, Streamlit, Azure OpenAI, Pandas, NumPy
# ====================================================================

import streamlit as st
import pandas as pd
from dotenv import load_dotenv
import numpy as np
import re
import os
import json
from openai import AzureOpenAI

# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()

st.set_page_config(page_title="AI Data Analyst", layout="wide")
st.title("AI Data Analyst — Marketing Intelligence Tool")
st.caption("Upload your marketing dataset and ask questions in natural language.")

# ====================================================================
#  METRIC ENGINE
# ====================================================================
def safe_div(a, b):
    """Safe division to avoid ZeroDivisionError."""
    try:
        a = float(a)
        b = float(b)
        return None if b == 0 else a / b
    except (ValueError, TypeError):
        return None


def compute_metrics(df):
    """Computes accurate KPIs and numeric aggregates for the provided dataframe."""
    metrics = {}
    numeric_df = df.select_dtypes(include=[np.number])

    # Totals & averages
    totals = numeric_df.sum(numeric_only=True).to_dict()
    metrics["Totals"] = {k: float(v) for k, v in totals.items()}

    avgs = numeric_df.mean(numeric_only=True).to_dict()
    metrics["Averages"] = {k: float(v) for k, v in avgs.items()}

    # KPI calculations
    if "Clicks" in totals and "Impressions" in totals:
        ctr = safe_div(totals.get("Clicks", 0), totals.get("Impressions", 0))
        metrics["CTR %"] = round(ctr * 100, 2) if ctr is not None else None

    if "Video Views" in totals and "Impressions" in totals:
        vtr = safe_div(totals.get("Video Views", 0), totals.get("Impressions", 0))
        metrics["VTR %"] = round(vtr * 100, 2) if vtr is not None else None

    if "Spend" in totals and "Clicks" in totals:
        cpc = safe_div(totals.get("Spend", 0), totals.get("Clicks", 0))
        metrics["CPC"] = round(cpc, 4) if cpc is not None else None

    if "Conversions" in totals and "Clicks" in totals:
        cvr = safe_div(totals.get("Conversions", 0), totals.get("Clicks", 0))
        metrics["CVR %"] = round(cvr * 100, 2) if cvr is not None else None

    if "Revenue" in totals and "Spend" in totals:
        roas = safe_div(totals.get("Revenue", 0), totals.get("Spend", 0))
        metrics["ROAS"] = round(roas, 3) if roas is not None else None

    return metrics


# ====================================================================
#  ENTITY DETECTION & SUBSET METRICS
# ====================================================================
def extract_entity(question):
    """Detects entities from natural-language questions using pattern matching."""
    q = question.lower().strip()

    # Structured patterns
    patterns = [
        r"performance of ['\"]?([^'\"]+)['\"]?",
        r"performance for ['\"]?([^'\"]+)['\"]?",
        r"how did ['\"]?([^'\"]+)['\"]? perform",
        r"summary for ['\"]?([^'\"]+)['\"]?",
        r"report for ['\"]?([^'\"]+)['\"]?",
        r"results for ['\"]?([^'\"]+)['\"]?",
        r"show ['\"]?([^'\"]+)['\"]?"
    ]

    for p in patterns:
        m = re.search(p, q)
        if m:
            return m.group(1).strip()

    # Short-form patterns (e.g., "facebook performance")
    short_patterns = [
        r"^([^ ]+) performance$",
        r"^([^ ]+) results$",
        r"^([^ ]+) report$",
        r"^([^ ]+) insights$",
        r"^([^ ]+) summary$"
    ]

    for p in short_patterns:
        m = re.search(p, q)
        if m:
            return m.group(1).strip()

    # Single keyword queries
    if len(q.split()) == 1:
        return q

    return None


def find_matching_columns(df, value):
    """Return list of columns where the value appears (case-insensitive, substring)."""
    matches = []
    if not value or value.strip() == "":
        return matches
    val = value.strip().lower()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        col_series = df[col].astype(str).str.lower()
        if col_series.str.contains(re.escape(val)).any():
            matches.append(col)
    return matches


def compute_subset_metrics(df, entity):
    """
    For an entity, find matching columns and compute metrics per match.
    Returns the best subset metrics (largest row_count) and the matched column name(s).
    """
    matched_cols = find_matching_columns(df, entity)
    if not matched_cols:
        return None, []

    results = {}
    for col in matched_cols:
        mask = df[col].astype(str).str.lower().str.contains(
            re.escape(entity.lower()), na=False
        )
        subset = df[mask]
        results[col] = {
            "row_count": int(len(subset)),
            "metrics": compute_metrics(subset)
        }

    # Choose best match by row_count (largest)
    best_col = max(results.keys(), key=lambda c: results[c]["row_count"])
    best_result = results[best_col]
    best_result["all_matches"] = results
    return best_result, [best_col]


# ====================================================================
#  AI CONTEXT / PROMPT BUILDER
# ====================================================================
def build_ai_context(df, global_metrics, question):
    """
    Builds optimized context for the LLM.
    If entity detected with valid subset: sends subset metrics ONLY.
    Otherwise: sends global metrics.
    Always includes a structural preview (not for math).
    """
    entity = extract_entity(question)
    preview_limit = 25
    df_preview = df.head(preview_limit).to_json(orient="records")

    if entity:
        subset_info, matched_cols = compute_subset_metrics(df, entity)
        if subset_info and subset_info.get("row_count", 0) > 0:
            context_text = f"""
You are an expert BI analyst.

USER QUESTION:
{question}

ENTITY DETECTED: "{entity}"
MATCHED COLUMN USED: {matched_cols[0]}
SUBSET ROWS: {subset_info['row_count']}

**IMPORTANT RULES** (follow exactly):
- If subset_metrics exist, IGNORE global metrics completely.
  Do NOT use totals from preview or global values — only the subset_metrics dictionary is valid.
- DO NOT use global metrics or the dataset preview for any sums or rates.
- The dataset preview below is for structure/column names only; do not compute totals from it.

SUBSET_METRICS:
{json.dumps(subset_info['metrics'], indent=2)}

DATASET PREVIEW (first {preview_limit} rows, structure only):
{df_preview}

Answer with:
1) Short explanation/context (rows used, column matched)
2) Short KPI summary (headline numbers from subset_metrics)
3) 1-2 actionable recommendations
"""
            return context_text

    # No entity or no subset found — use global metrics
    context_text = f"""
You are an expert BI analyst.

USER QUESTION:
{question}

**IMPORTANT RULES**:
- Use ONLY the provided "global_metrics" when answering this request (do not infer numbers from the preview).
- The dataset preview below is for structure/column names only; do not compute totals from it.

GLOBAL_METRICS:
{json.dumps(global_metrics, indent=2)}

DATASET PREVIEW (first {preview_limit} rows, structure only):
{df_preview}

### RESPONSE FORMAT (MANDATORY)

Answer as a BI consultant. Your response must include:

1. **Short Explanation/Context**
   - Provide a two-line definition / dictionary-based result based on user query.

2. **Headline Summary**
   - 2-4 key KPIs directly related to the user's question.
   - Use marketing terminology depending on the metric type (CPM, CTR, CPA, ROAS, etc.)

3. **Detailed Interpretation**
   - What does the result mean?
   - Provide directional context (e.g., high/low efficiency, strong/weak performance).
   - If relevant, compare ratios (like CTR, CVR, ROAS) instead of raw values.

4. **Drivers & Patterns**
   - Identify potential reasons for performance.
   - Call out anomalies if something looks disproportionate.

5. **Quality Assessment**
   - Indicate if the data volume (row_count) is statistically meaningful or too small.

6. **Actionable Recommendations**
   - 2-4 tactical next steps.

Write in a structured, friendly, analytical tone.
"""
    return context_text


# ====================================================================
#  OPENAI CLIENT
# ====================================================================
@st.cache_resource
def get_openai_client():
    """Initializes the Azure OpenAI client using environment variables."""
    return AzureOpenAI(
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
    )


def ask_ai(question, context):
    """Sends the built context and user question to Azure OpenAI."""
    client = get_openai_client()
    try:
        response = client.chat.completions.create(
            model=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
            messages=[
                {"role": "system", "content": context},
                {"role": "user", "content": question}
            ],
            temperature=0.12,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: Unable to get AI response. Please check your API configuration."


# ====================================================================
#  UI
# ====================================================================
uploaded_file = st.file_uploader("Upload Marketing Dataset", type=["xlsx", "xls"])

if uploaded_file:
    df = pd.read_excel(uploaded_file)
    df.columns = [str(c).strip() for c in df.columns]

    st.success(f"Dataset loaded — {len(df):,} rows, {len(df.columns)} columns.")
    st.write("### Data Preview (first 10 rows)")
    st.dataframe(df.head(10))

    # Precompute global metrics
    global_metrics = compute_metrics(df)
    st.write("### Auto-Detected Metrics (Global)")
    st.json(global_metrics)

    question = st.text_input("Ask a question about this data:")

    if question:
        with st.spinner("Analyzing..."):
            context = build_ai_context(df, global_metrics, question)
            answer = ask_ai(question, context)

        st.write("### AI Insights")
        st.info(answer)

else:
    st.info("Upload a marketing dataset (Excel) to get started.")
