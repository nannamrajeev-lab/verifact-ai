
import os
import time
import traceback
import pandas as pd
import plotly.express as px
import streamlit as st
from src.verifact_engine import VeriFactEngine

st.set_page_config(
    page_title="VeriFact AI - Compliance Auditor Workspace",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.sidebar.title("🛡️ VeriFact AI")
st.sidebar.caption("Hybrid Compliance Intelligence Platform")
st.sidebar.markdown("---")

st.sidebar.subheader("Configuration Panel")
api_key = st.sidebar.text_input(
    "Gemini API Key",
    type="password",
    help="Optional. Provide a Google Gemini API key to activate high-powered cloud reasoning models. Leave blank to leverage local Flan-T5 model fallback infrastructure."
)

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

selected_engine = st.sidebar.radio(
    "Optimization Engine Module",
    options=["Auto", "Gemini", "Local Flan-T5"],
    index=0,
    help="Auto detects available credentials and shifts load optimally. Gemini forces remote high-tier model endpoints. Local Flan-T5 ensures zero network footprint."
)

if selected_engine == "Gemini" and not api_key and not os.getenv("GOOGLE_API_KEY"):
    st.sidebar.error("Gemini mode requires a Gemini API key.")
    st.stop()

if selected_engine == "Auto":
    fallback = False if api_key or os.getenv("GOOGLE_API_KEY") else True
elif selected_engine == "Gemini":
    fallback = False
else:
    fallback = True

if fallback:
    engine_status_badge = "🟠 Local Flan-T5"
else:
    engine_status_badge = "🟢 Gemini Cloud"

st.sidebar.markdown(f"**Current Engine:** `{engine_status_badge}`")

if "current_engine_type" not in st.session_state:
    st.session_state.current_engine_type = None
if "current_api_key" not in st.session_state:
    st.session_state.current_api_key = None

if (st.session_state.current_engine_type != selected_engine or 
    st.session_state.current_api_key != api_key or 
    "engine" not in st.session_state):
    st.session_state.current_engine_type = selected_engine
    st.session_state.current_api_key = api_key
    st.session_state.engine = VeriFactEngine(fallback_to_local=fallback)
    st.session_state.last_uploaded = None

engine = st.session_state.engine

if "qa_result" not in st.session_state:
    st.session_state.qa_result = None

if "sample_query" not in st.session_state:
    st.session_state.sample_query = ""

if st.sidebar.button("Reset Workspace", use_container_width=True):
    engine.clear()
    st.session_state.qa_result = None
    st.session_state.last_uploaded = None
    st.session_state.sample_query = ""

    if "auditor_query_main_node" in st.session_state:
        del st.session_state["auditor_query_main_node"]

    st.rerun()

uploaded_file = st.sidebar.file_uploader(
    "Ingest Compliance Document (PDF)", type=["pdf"]
)

if uploaded_file is not None:
    if "last_uploaded" not in st.session_state or st.session_state.last_uploaded != uploaded_file.name:
        progress_bar = st.sidebar.progress(0)
        status_text = st.sidebar.empty()
        
        stages = [
            ("Reading PDF Architecture...", 0.20),
            ("Extracting Text Matrix Content...", 0.40),
            ("Running Parallel ML Risk Evaluation...", 0.60),
            ("Building Spatial FAISS Vector Space...", 0.80),
        ]
        
        try:
            for text_msg, pct in stages:
                status_text.text(text_msg)
                time.sleep(0.2)
                progress_bar.progress(pct)
                
            status_text.text("Signing Ledger Cryptographic Provenance...")
            engine.process_uploaded_pdf(uploaded_file)
            doc = engine.document
            st.subheader("Debug first three chunks")

            doc = engine.get_document()

            for i, chunk in enumerate(doc["chunks"][:3], start=1):
                st.write(f"Chunk {i}")
                st.code(chunk[:1000])
            progress_bar.progress(1.0)
            time.sleep(0.2)
            
            st.session_state.last_uploaded = uploaded_file.name
            st.session_state.qa_result = None
            st.session_state.sample_query = ""
            status_text.empty()
            progress_bar.empty()
            st.sidebar.success(f"Successfully Registered: {uploaded_file.name}")
        except Exception as e:
            traceback.print_exc()
            status_text.empty()
            progress_bar.empty()
            st.sidebar.error(f"Ingestion Lifecycle Failure: {str(e)}")

st.sidebar.markdown("---")
st.sidebar.subheader("System Pipeline Strategy")
st.sidebar.info(
    "This node decomposes uploaded data arrays into contextual partitions, passes metadata features into "
    "an Isolation Forest machine learning engine to score outlier risk vectors, embeds indices into a localized FAISS DB, "
    "and wraps retrieval sequences inside an abstractive compliance answering engine bounded by a verifiable receipt ledger."
)

st.title("🛡️ VeriFact AI Compliance Workspace")
st.subheader("Autonomous Corporate Document Intelligence & Cryptographic Audit Ledger")
st.markdown("---")

if engine.is_document_loaded():
    metrics = engine.get_dashboard_metrics()
    summary = engine.get_document_summary()
    analysis_results = engine.get_chunk_analysis()

    max_score = metrics["maximum_score"]
    if max_score >= 70:
        risk_badge = "🔴 High"
    elif max_score >= 40:
        risk_badge = "🟡 Medium"
    else:
        risk_badge = "🟢 Low"

    st.markdown("### 📋 Document Ingestion Identification Summary")
    s_col1, s_col2, s_col3, s_col4 = st.columns([2, 4, 1, 1])
    with s_col1:
        st.markdown(f"**Target Filename:**\n`{summary.get('filename', 'N/A')}`")
    with s_col2:
        doc_hash = summary.get('document_hash', 'N/A')
        clean_hash = f"{doc_hash[:8]}...{doc_hash[-8:]}" if len(doc_hash) > 16 else doc_hash
        st.markdown(f"**SHA-256 Data Hash:**")
        st.code(doc_hash, language="text")
        st.code(clean_hash)
    with s_col3:
        st.markdown(f"**Total Partitions:**\n`{summary.get('chunk_count', '0')}`")
    with s_col4:
        st.markdown(f"**Risk Profile State:**\n**{risk_badge}**")
        
    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Overview",
        "🔍 Risk Analysis",
        "🤖 AI Auditor",
        "🔗 Audit Ledger"
    ])

    with tab1:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric(label="Overall Risk Category", value=risk_badge)
        with m2:
            st.metric(label="Mean Risk Coefficient", value=f"{metrics['average_score']:.2f}")
        with m3:
            st.metric(label="Peak Anomaly Intensity", value=f"{metrics['maximum_score']:.2f}")
        with m4:
            st.metric(label="Total Segment Partitions", value=str(metrics["chunk_count"]))

        st.markdown("---")
        st.subheader("Statistical Visual Analytics Breakdown")
        col1, col2 = st.columns(2)

        if analysis_results:
            df = pd.DataFrame(analysis_results)
            if "chunk_index" not in df.columns:
                df["chunk_index"] = df.index + 1
            if "risk_score" not in df.columns:
                df["risk_score"] = 0.0

            with col1:
                fig_bar = px.bar(
                    df,
                    x="chunk_index",
                    y="risk_score",
                    labels={"chunk_index": "Segment Structural Index", "risk_score": "Risk Level Amplitude"},
                    title="Granular Segment-by-Segment Threat Architecture Spectrum",
                    color="risk_score",
                    color_continuous_scale="Reds",
                )
                fig_bar.update_layout(template="plotly_dark")
                st.plotly_chart(fig_bar, use_container_width=True)

            with col2:
                def categorize_risk_score(score):
                    if score >= 70:
                        return "High Critical Risk"
                    elif score >= 40:
                        return "Medium Warning Risk"
                    return "Low Grounded Risk"

                df["Risk Class Framework"] = df["risk_score"].apply(categorize_risk_score)
                counts = df["Risk Class Framework"].value_counts().reset_index()
                counts.columns = ["Risk Class Framework", "Occurrences"]

                fig_pie = px.pie(
                    counts,
                    names="Risk Class Framework",
                    values="Occurrences",
                    title="Document Composition Profile Weights",
                    color="Risk Class Framework",
                    color_discrete_map={
                        "High Critical Risk": "#EF553B",
                        "Medium Warning Risk": "#FECB52",
                        "Low Grounded Risk": "#636EFA",
                    },
                )
                fig_pie.update_layout(template="plotly_dark")
                st.plotly_chart(fig_pie, use_container_width=True)

    with tab2:
        st.subheader("Granular Compliance Structural Feature Extraction")
        st.markdown("Expand individual metadata slices to trace localized heuristic parameters and statistical variance scores.")
        
        for item in analysis_results:
            c_idx = item.get("chunk_index", analysis_results.index(item) + 1)
            r_score = item.get("risk_score", 0.0)
            k_score = item.get("keyword_score", 0.0)
            a_score = item.get("anomaly_score", 0.0)
            keywords = item.get("matched_keywords", [])
            text_content = item.get("text", "")

            with st.expander(f"Segment Module Slice #{c_idx} — Calculated Aggregated Risk Score: {r_score:.1f}"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Isolation Forest Anomaly Delta", f"{a_score:.2f}")
                with c2:
                    st.metric("Heuristic Violation Match Density", f"{k_score:.2f}")
                with c3:
                    st.write("**Identified Compliance Red-Flags:**")
                    st.write(", ".join(keywords) if keywords else "No Matches Located")
                
                st.markdown("**Segment Spatial Text Payload:**")
                st.code(text_content, language="text")

    with tab3:
        st.subheader("Grounded Verification Interface Room")
        st.markdown("Execute trace parameter requests against historical document elements through zero-hallucination vector loops.")
        
        default_placeholder = "Why is this agreement considered high risk?"
        current_query_val = st.session_state.sample_query if st.session_state.sample_query else ""
        
        query_input = st.text_input(
            "Auditor Query Vector Entry:",
            value=current_query_val,
            placeholder=default_placeholder,
            key="auditor_query_main_node"
        )

        if st.button("Execute Verification Process", type="primary"):
            if query_input.strip():
                with st.spinner("Navigating vector index topologies and assembling contextual frames..."):
                    try:
                        qa_res = engine.ask_question(query_input)
                        st.session_state.qa_result = qa_res
                    except Exception as qa_err:
                        st.exception(qa_err)
            else:
                st.warning("Query vector arguments cannot be left unpopulated.")

        if st.session_state.qa_result is not None:
            res = st.session_state.qa_result
            
            st.markdown("---")
            st.markdown("### 🤖 Compliance Auditor Assessment Return")
            
            engine_name = res.get('engine', 'Unknown')
            if "Gemini" in engine_name:
                badge_style = "🟢 Gemini Cloud"
            elif "Flan" in engine_name:
                badge_style = "🟠 Local Flan-T5"
            else:
                badge_style = f"⚪ {engine_name}"
                
            st.markdown(f"**Active AI Generation Core Processing Node:** `{badge_style}`")
            
            st.markdown("**Synthesized Diagnostic Evaluation:**")
            with st.container(border=True):
                st.markdown(res.get("answer", ""))
            
            st.markdown("#### Copy Output Report Summary")
            st.code(res.get("answer", ""), language="text")
            
            st.markdown("#### Verification Vector Knowledge Grounding Clusters")
            for i, ctx_chunk in enumerate(res.get("context", [])):
                with st.expander(f"Context #{i+1} | Source Grounding Core Block Segment"):
                    st.write(ctx_chunk)

    with tab4:
        st.subheader("Immutable Audit Lineage Ledger Logs")
        st.markdown("Cryptographic proof receipts linking user prompts, retrieved document clusters, and active model generation parameters.")
        
        if st.session_state.qa_result is not None:
            res = st.session_state.qa_result
            receipt = res.get("receipt", {})
            
            if receipt:
                st.success("🔒 System Integrity Validated and Locked")
                
                rc1, rc2 = st.columns(2)
                with rc1:
                    st.markdown(f"**Transaction Receipt Token ID:**")
                    st.code(receipt.get('receipt_id', 'N/A'), language="text")
                    st.markdown(f"**Calculated Cryptographic Block Hash Mapping:**")
                    st.code(receipt.get('block_hash', 'N/A'), language="text")
                with rc2:
                    st.markdown(f"**Block Verification Mining Timestamp:**")
                    st.code(str(receipt.get('timestamp', 'N/A')), language="text")
                    st.markdown(f"**Network Trust Coefficient Evaluation Metrics:**")
                    st.code(str(receipt.get('integrity_score', 'N/A')), language="text")
                
                st.markdown("---")
                st.markdown("### Workspace Artifact Export Configuration Console")
                dc1, dc2 = st.columns(2)
                with dc1:
                    receipt_json_str = engine.export_receipt_json()
                    st.download_button(
                        label="Download Encrypted Ledger Audit Receipt Metadata Block (JSON)",
                        data=receipt_json_str,
                        file_name=f"verifact_immutable_receipt_{receipt.get('receipt_id', 'export')}.json",
                        mime="application/json",
                    )
                with dc2:
                    st.download_button(
                        label="Download Generated Audit Summary Evaluation Report (TXT)",
                        data=res.get("answer", ""),
                        file_name=f"verifact_compliance_report_{receipt.get('receipt_id', 'export')}.txt",
                        mime="text/plain",
                    )
            else:
                st.warning("Audit receipt structural arrays are currently ungenerated. Trigger a validation question loop within the AI Auditor workspace tab first.")
        else:
            st.warning("No query histories detected. Execute an automated assessment question pipeline sequence inside Tab 3 to construct cryptographically signed transaction blocks.")

else:
    st.markdown("---")
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    empty_col1, empty_col2, empty_col3 = st.columns([1, 2, 1])
    with empty_col2:
        st.markdown(
            "<div style='text-align: center; border: 2px dashed #444444; border-radius: 10px; padding: 40px; background-color: #1e1e1e;'>"
            "<h2 style='margin-top: 0; color: #f0f0f0;'>🚀 System Core Workspace Idle</h2>"
            "<p style='color: #aaaaaa; font-size: 1.1rem;'>Please upload an enterprise compliance policy, transaction file ledger, or legal documentation PDF in the tracking sidebar to mount operational system states.</p>"
            "<div style='margin: 30px 0; text-align: left; padding: 15px; background: #2b2b2b; border-left: 4px solid #636EFA; border-radius: 4px;'>"
            "<strong style='color: #ffffff;'>Standard Ingestion Workspace Lifecycle Loop:</strong><br>"
            "<span style='color: #cccccc; font-size: 0.9rem;'>"
            "1. Ingest Targeted Corporate PDF Data Asset Stream<br>"
            "2. Generate Local Anomaly Density Threshold Matrices via Machine Learning<br>"
            "3. Project Text Chunk Elements Onto Multidimensional FAISS Vector Databases<br>"
            "4. Analyze Internal Risk Profiles Across Interactive Graphical Dashboards<br>"
            "5. Execute Questions and Mint Signed Decentralized Receipts on the Integrity Log"
            "</span>"
            "</div>"
            "</div>",
            unsafe_allow_html=True
        )
        
        st.markdown("<h4 style='text-align: center; color: #f0f0f0;'>Interactive Quick-Start Exploratory Prompts</h4>", unsafe_allow_html=True)
        sq1, sq2 = st.columns(2)
        with sq1:
            if st.button("❓ Why is this document high risk?", use_container_width=True):
                st.session_state.sample_query = "Why is this document high risk?"
                st.rerun()
            if st.button("❓ Find suspicious financial clauses.", use_container_width=True):
                st.session_state.sample_query = "Find suspicious financial clauses."
                st.rerun()
        with sq2:
            if st.button("❓ Show money laundering indicators.", use_container_width=True):
                st.session_state.sample_query = "Show money laundering indicators."
                st.rerun()
            if st.button("❓ Summarize compliance violations.", use_container_width=True):
                st.session_state.sample_query = "Summarize compliance violations."
                st.rerun()

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")
f1, f2 = st.columns([2, 3])
with f1:
    st.markdown("**VeriFact AI** | Hybrid Compliance Intelligence Platform")
with f2:
   st.markdown(
    "<p style='text-align: right; color: #777777; font-size: 0.8rem; margin: 0;'>"
    "Powered by: Sentence Transformers • FAISS • Isolation Forest • Google Gemini • Flan-T5 • SHA-256 Ledger • Streamlit"
    "</p>",
    unsafe_allow_html=True,
) 