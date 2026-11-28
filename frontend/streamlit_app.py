import streamlit as st
import httpx
import pandas as pd
from datetime import datetime
import json
import os

# Set up page configurations
st.set_page_config(
    page_title="PhishLens - Explainable Phishing Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Accents, chips, boxes)
st.markdown("""
<style>
    .metric-card {
        background-color: #1e293b; border-radius: 8px; padding: 16px; margin: 8px 0px; border-left: 5px solid #3b82f6;
    }
    .token-chip {
        display: inline-block; padding: 4px 12px; margin: 4px;
        border-radius: 16px; font-size: 0.9rem; font-weight: 600;
        color: #0f172a;
    }
    .finding-item {
        padding: 8px 12px; margin: 6px 0px; border-radius: 6px; font-size: 0.95rem;
    }
    .finding-danger { background-color: #fef2f2; border-left: 4px solid #ef4444; color: #991b1b; }
    .finding-warning { background-color: #fffbeb; border-left: 4px solid #f59e0b; color: #92400e; }
    .finding-safe { background-color: #f0fdf4; border-left: 4px solid #22c55e; color: #166534; }
    .threat-tag {
        font-weight: 700; font-size: 1.1rem; padding: 4px 10px; border-radius: 4px; display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# API coordinates
if os.path.exists("/.dockerenv"):
    API_BASE = "http://backend:8000/api/v1"
else:
    API_BASE = "http://localhost:8000/api/v1"

# Initialize Session State
if "api_url" not in st.session_state:
    st.session_state.api_url = API_BASE

# Sidebar Navigation
st.sidebar.title("🛡️ PhishLens")
st.sidebar.markdown("*Explainable AI Security*")
st.sidebar.divider()

nav = st.sidebar.radio(
    "Navigation Menu",
    ["🔍 Threat Scan Center", "📊 Dashboard Analytics", "⚙️ Connection Settings"]
)

# ── NAVIGATION: THREAT SCAN CENTER ────────────────────────────────────────────
if nav == "🔍 Threat Scan Center":
    st.title("🔍 Real-time Phishing Scan Center")
    st.markdown("Submit suspicious text, upload EML files, or upload screenshots for advanced OCR analysis.")
    st.divider()

    scan_type = st.tabs(["📩 Raw Text / Copy-Paste", "✉️ EML File Upload", "📸 Screenshot OCR Upload"])

    # 1. Plain text scanner
    with scan_type[0]:
        st.subheader("Paste Email or SMS Content")
        email_text = st.text_area(
            "Content to Scan",
            height=200,
            placeholder="URGENT: Your account access has been restricted. Sign in immediately to resolve: http://verify-secure-login.com"
        )
        scan_btn_txt = st.button("Scan Text Content", type="primary")

        if scan_btn_txt and email_text.strip():
            with st.spinner("Analyzing message indicators..."):
                try:
                    with httpx.Client(timeout=45.0) as client:
                        resp = client.post(
                            f"{st.session_state.api_url}/analyze/email",
                            json={"text": email_text}
                        )
                        if resp.status_code == 201:
                            st.session_state.last_result = resp.json()
                            st.success("Analysis complete!")
                        else:
                            st.error(f"Backend API error: {resp.text}")
                except Exception as e:
                    st.error(f"Request failed: {e}")

    # 2. EML file uploader
    with scan_type[1]:
        st.subheader("Upload EML Document")
        eml_file = st.file_uploader("Upload standard email file (.eml)", type=["eml"])
        scan_btn_eml = st.button("Scan EML File", type="primary", disabled=(eml_file is None))

        if scan_btn_eml and eml_file:
            with st.spinner("Parsing email body..."):
                try:
                    files = {"file": (eml_file.name, eml_file.getvalue(), "message/rfc822")}
                    with httpx.Client(timeout=45.0) as client:
                        resp = client.post(
                            f"{st.session_state.api_url}/analyze/email/upload",
                            files=files
                        )
                        if resp.status_code == 201:
                            st.session_state.last_result = resp.json()
                            st.success("Analysis complete!")
                        else:
                            st.error(f"Backend API error: {resp.text}")
                except Exception as e:
                    st.error(f"Request failed: {e}")

    # 3. Screenshot OCR uploader
    with scan_type[2]:
        st.subheader("Scan Screenshot Image")
        img_file = st.file_uploader("Upload email/message screenshot", type=["png", "jpg", "jpeg"])
        scan_btn_img = st.button("Extract & Scan Image", type="primary", disabled=(img_file is None))

        if scan_btn_img and img_file:
            with st.spinner("Running OCR text extraction..."):
                try:
                    files = {"file": (img_file.name, img_file.getvalue(), img_file.type)}
                    with httpx.Client(timeout=45.0) as client:
                        resp = client.post(
                            f"{st.session_state.api_url}/analyze/screenshot",
                            files=files
                        )
                        if resp.status_code == 201:
                            st.session_state.last_result = resp.json()
                            st.success("OCR text extracted and analyzed!")
                        else:
                            st.error(f"Backend API error: {resp.text}")
                except Exception as e:
                    st.error(f"Request failed: {e}")

    # RENDER ANALYSIS RESULTS
    if "last_result" in st.session_state:
        res = st.session_state.last_result
        st.divider()

        # Composite Risk Header. Render user-controlled values as text, never HTML.
        verdict = str(res.get("prediction_label", "Unknown"))
        risk_score = float(res.get("risk_score", 0))
        st.metric("Composite heuristic risk index", f"{risk_score:.1f}/100", delta=verdict)

        col1, col2 = st.columns([1, 1])
        with col1:
            st.subheader("🛡️ Rule-based Indicators")
            if res.get("rules_triggered"):
                for rule in res["rules_triggered"]:
                    st.markdown(f"**[{str(rule['severity']).upper()}] {rule['rule_name']}**")
                    st.write(rule["reason"])
            else:
                st.success("No heuristic rules triggered.")

            st.subheader("🌐 URL Intelligence Scan")
            if res.get("url_findings"):
                for finding in res["url_findings"]:
                    st.write({
                        "url": finding.get("url"),
                        "status": "SUSPICIOUS INDICATOR" if finding.get("is_suspicious") else "No heuristic flag",
                        "entropy": finding.get("entropy"),
                        "flags": finding.get("flags", [])
                    })
            else:
                st.info("No URLs detected in the message body.")

        with col2:
            st.subheader("🤖 GenAI Security Analyst Report")
            report = res.get("llm_report")
            if report:
                st.write("**Threat classification:**", report.get("threat_type", "Unknown"))
                st.write("**Severity:**", report.get("severity", "Unknown"))
                st.markdown("**Executive Summary:**")
                st.info(report.get("executive_summary", ""))
                st.markdown("**Technical Assessment:**")
                st.write(report.get("summary", ""))
                st.markdown("**Threat Indicators:**")
                for indicator in report.get("indicators", []):
                    st.write(f"- {indicator}")
                st.markdown("**Recommendations:**")
                st.warning(report.get("recommendations", ""))
            else:
                st.warning("No GenAI report generated for this analysis.")

        st.divider()
        st.subheader("🔬 Token-Level Gradient Attribution Proxy")
        st.caption("Scores are gradient-times-input attribution approximations, not Integrated Gradients or proof of causality. Positive scores support the phishing class; negative scores oppose it.")
        attributions = res.get("token_attributions", [])
        if attributions:
            st.dataframe(attributions, use_container_width=True, hide_index=True)
        else:
            st.info("No token attribution data was returned.")
        st.caption(f"Model: {res.get('model_version', 'unknown')} | Latency: {float(res.get('processing_time', 0)):.3f}s")


# ── NAVIGATION: DASHBOARD ANALYTICS ───────────────────────────────────────────
elif nav == "📊 Dashboard Analytics":
    st.title("📊 Model Metrics & Benchmark Analytics")
    st.markdown("Performance results and benchmark comparison charts for " "Logistic Regression, SVM, Random Forest, XGBoost, and DistilBERT.")
    st.divider()

    # 1. Model Benchmark Reports
    st.subheader("🏆 Trained Models Comparison")
    st.markdown("Comparison of validation and test performance across five trained classifiers.")
    if os.path.exists("experiments/benchmark_report.csv"):
        df_bench = pd.read_csv("experiments/benchmark_report.csv")
        st.dataframe(df_bench, hide_index=True)
        
        # Show image if exists
        if os.path.exists("experiments/model_comparison_metrics.png"):
            st.image("experiments/model_comparison_metrics.png", caption="Evaluation Metrics Comparison Chart")
    else:
        st.info("No benchmark results found. Run model training first to generate performance reports.")


# ── NAVIGATION: CONNECTION SETTINGS ───────────────────────────────────────────
elif nav == "⚙️ Connection Settings":
    st.title("⚙️ System Connection Settings")
    st.markdown("Review configuration endpoints for database connectivity and security analysis LLMs.")
    st.divider()

    st.subheader("API Server Coordinates")
    new_api_url = st.text_input("FastAPI Base Endpoint:", value=st.session_state.api_url)
    if st.button("Update Coordinates"):
        st.session_state.api_url = new_api_url
        st.success(f"Updated backend endpoint to {new_api_url}")

    st.divider()

    st.subheader("Service Connection Tests")
    
    # Test FastAPI connection
    try:
        with httpx.Client(timeout=3.0) as client:
            r = client.get(f"{st.session_state.api_url}/health")
            if r.status_code == 200:
                st.success("✔ FastAPI Backend Service: ONLINE")
            else:
                st.error("❌ FastAPI Backend Service: ERROR")
    except Exception as e:
        st.error(f"❌ FastAPI Backend Service: OFFLINE ({e})")
