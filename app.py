import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, pipeline
import numpy as np
import re
import time
import pandas as pd
import io
import google.generativeai as genai

# =============================================================================
# 1. MODEL DEFINITIONS
# =============================================================================

class PrunerMLP(nn.Module):
    def __init__(self, in_dim, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, embeddings):
        # embeddings: (batch, seq_len, embed_dim)
        x = self.act(self.fc1(embeddings))
        out = self.fc2(x).squeeze(-1)  # (batch, seq_len)
        return out

# =============================================================================
# 2. CACHED LOADING
# =============================================================================

@st.cache_resource
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load BERT
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", use_fast=True)
    base_model = AutoModel.from_pretrained("distilbert-base-uncased").to(device)
    base_model.eval()

    # Load Sentiment Analyzer (Feature 1)
    sentiment_model = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english", device=0 if device=="cuda" else -1)

    # Load Custom Pruner
    embed_dim = base_model.config.hidden_size
    pruner = PrunerMLP(in_dim=embed_dim)
    try:
        pruner.load_state_dict(torch.load("pruner_ckpt/pruner.pth", map_location=device))
        st.sidebar.success("✅ Models loaded successfully!")
    except FileNotFoundError:
        st.sidebar.error("❌ pruner.pth not found in pruner_ckpt/")
    
    pruner.to(device)
    pruner.eval()
    
    return tokenizer, base_model, pruner, sentiment_model, device

# =============================================================================
# 3. HEURISTICS & PRUNING LOGIC
# =============================================================================

financial_terms = {
    "revenue","revenues","eps","earnings","guidance","margin","profit","loss","cash",
    "operating","growth","forecast","sales","outlook", "dividend", "ebitda"
}

number_pattern   = re.compile(r'\b\d[\d,\.]*\b')
percent_pattern  = re.compile(r'\b\d+(\.\d+)?%')
currency_pattern = re.compile(r'(\$[\d,\,\.]+)|\bUSD\b|\bEUR\b|\bGBP\b|£|€', re.IGNORECASE)
year_pattern     = re.compile(r'\b(19|20)\d{2}\b')
quarter_pattern  = re.compile(r'\bQ[1-4]\b', re.IGNORECASE)

def get_must_keep_mask(segment_ids, tokenizer):
    text = tokenizer.decode(segment_ids, clean_up_tokenization_spaces=True)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    tokens = enc.tokens()

    spans = []
    patterns = (currency_pattern, percent_pattern, number_pattern, year_pattern, quarter_pattern)
    for p in patterns:
        for m in p.finditer(text):
            spans.append((m.start(), m.end()))

    low = text.lower()
    for kw in financial_terms:
        start = 0
        while True:
            idx = low.find(kw, start)
            if idx == -1: break
            spans.append((idx, idx + len(kw)))
            start = idx + len(kw)

    mask = [False] * len(offsets)
    for i, (s, e) in enumerate(offsets):
        for (ss, ee) in spans:
            if not (e <= ss or s >= ee):
                mask[i] = True
                break
        tok = tokens[i].replace("##", "")
        if tok.isupper() and len(tok) <= 5:
            mask[i] = True
            
    return np.array(mask, dtype=bool)

def compute_complexity(text, tokenizer):
    tokens = tokenizer.tokenize(text)
    L = max(len(tokens), 1)
    digits = sum(tok.isdigit() for tok in tokens)
    fws = sum(tok.lower() in financial_terms for tok in tokens)
    upp = sum(tok.isupper() for tok in tokens)
    return min(1.0, 0.6*(digits/L) + 0.3*(fws/L) + 0.1*(upp/L))

def process_text_in_chunks(text, tokenizer, base_model, pruner, device, threshold_adj):
    # Tokenize full text
    full_enc = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
    full_ids = full_enc["input_ids"]
    all_tokens = tokenizer.convert_ids_to_tokens(full_ids)
    
    chunk_size = 512
    all_scores = []
    
    for i in range(0, len(full_ids), chunk_size):
        chunk = full_ids[i : i + chunk_size]
        actual_len = len(chunk)
        padded_chunk = chunk + [tokenizer.pad_token_id] * (512 - actual_len)
        
        with torch.no_grad():
            tensor_chunk = torch.tensor([padded_chunk]).to(device)
            mask = [1] * actual_len + [0] * (512 - actual_len)
            tensor_mask = torch.tensor([mask]).to(device)
            embeds = base_model(tensor_chunk, attention_mask=tensor_mask).last_hidden_state
            scores = pruner(embeds).squeeze(0).cpu().numpy()
        
        mk_mask = get_must_keep_mask(padded_chunk, tokenizer)
        scores[mk_mask] = 10.0  # Boosted for heatmap clarity
        all_scores.extend(scores[:actual_len])
    
    all_scores = np.array(all_scores)
    # Filter out special tokens for threshold calculation
    finite_mask = (all_scores < 10.0)
    cutoff = np.percentile(all_scores[finite_mask], threshold_adj * 100) if any(finite_mask) else -999
    
    kept_ids = [fid for fid, score in zip(full_ids, all_scores) if score >= cutoff]
    
    # Prep heatmap data (Feature 2)
    # Normalize scores for CSS opacity (0.1 to 1.0)
    vis_scores = np.clip(all_scores, -2, 2)
    vis_scores = (vis_scores - vis_scores.min()) / (vis_scores.max() - vis_scores.min() + 1e-9)
    
    heatmap_data = []
    for tok, score, kept in zip(all_tokens, vis_scores, [s >= cutoff for s in all_scores]):
        if tok in ["[CLS]", "[SEP]", "[PAD]"]: continue
        heatmap_data.append({"token": tok, "score": score, "kept": kept})

    # Smooth scores for "Information Volatility" map (Feature 3)
    # We use a moving average to highlight dense clusters of information
    window_size = 15
    if len(all_scores) > window_size:
        # Avoid special tokens in trend for purity
        trend_scores = np.clip(all_scores, -2, 4) # cap outliers
        smoothed_trend = np.convolve(trend_scores, np.ones(window_size)/window_size, mode='valid')
    else:
        smoothed_trend = all_scores

    return tokenizer.decode(kept_ids, skip_special_tokens=True), len(full_ids), len(kept_ids), heatmap_data, smoothed_trend

def extract_financial_data(text):
    data = []
    # Use existing patterns to find key facts
    for m in currency_pattern.finditer(text):
        data.append({"Category": "Currency/Value", "Found": m.group()})
    for m in percent_pattern.finditer(text):
        data.append({"Category": "Percentage", "Found": m.group()})
    for m in year_pattern.finditer(text):
        data.append({"Category": "Year", "Found": m.group()})
    for m in quarter_pattern.finditer(text):
        data.append({"Category": "Quarter", "Found": m.group()})
    
    # Deduplicate and sort
    df = pd.DataFrame(data).drop_duplicates().reset_index(drop=True)
    return df

def get_sentiment(text, sentiment_model):
    res = sentiment_model(text[:512]) # Chunk for speed/model limit
    return res[0]['label'], res[0]['score']

def generate_llm_analysis(original, pruned, api_key):
    if not api_key:
        return "⚠️ Please provide a Gemini API Key in the sidebar to enable Neural Insights."
    
    try:
        genai.configure(api_key=api_key)
        # Using 1.5-flash for stability; update to 2.0 if needed
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        prompt = f"""
        As a senior financial NLP architect, provide a high-density intelligence report on this pruning operation.
        
        ORIGINAL TEXT (Truncated): {original[:1200]}
        PRUNED OUTPUT (Truncated): {pruned[:1200]}
        
        STRUCTURE YOUR RESPONSE EXACTLY AS FOLLOWS:
        
        ### 🎯 Pruning Rationale
        * [Brief point 1: Why specific conversational fluff was removed]
        * [Brief point 2: Rationale behind removing redundant descriptors]
        
        ### 💎 Information Retention
        * [Point 1: Identification of preserved high-value entities/metrics]
        * [Point 2: Validation of numerical data integrity]
        
        ### 📊 Efficiency Assessment
        * [Analyze the information-to-token ratio improvement]
        * [Final verdict on semantic health of the compressed text]
        
        Keep it concise and professional. No conversational filler in the response.
        """
        
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"❌ Analysis Error: {str(e)}"

# Professional Light Mode Heatmap (Compact)
def render_heatmap(heatmap_data):
    html = '<div style="font-family: \'Plus Jakarta Sans\', sans-serif; line-height: 1.6; background: #FFFFFF; padding: 18px; border-radius: 10px; border: 1px solid #E2E8F0; box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05);">'
    for item in heatmap_data:
        tok = item['token'].replace("##", "")
        if item['kept']:
            opacity = 0.12 + (0.35 * item['score'])
            color = f"rgba(16, 185, 129, {opacity})"
            html += f'<span style="background-color: {color}; color: #064E3B; padding: 1px 5px; margin: 1px; border-radius: 3px; font-weight: 600; font-size: 0.88em; border: 1px solid rgba(16, 185, 129, 0.15); display: inline-block;">{tok}</span>'
        else:
            html += f'<span style="color: #94A3B8; text-decoration: line-through; margin: 1px; font-size: 0.82em; opacity: 0.7;">{tok}</span>'
    html += '</div>'
    return html

# =============================================================================
# 4. STREAMLIT UI
# =============================================================================

st.set_page_config(page_title="FinPruner Pro | AI Transcript Intelligence", layout="wide", page_icon="📉")

# Premium Modern Tech Light Mode CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    
    /* Global Styles */
    .stApp {
        background-color: #F8FAFC;
    }

    /* Typography */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
        color: #1E293B;
    }

    /* Titles & Headers */
    h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: #0F172A !important;
        font-weight: 700 !important;
        letter-spacing: -0.01em !important;
        margin-bottom: 0.75rem !important;
    }
    
    p, span, label {
        color: #475569 !important;
        font-size: 0.95rem !important;
    }

    /* Sidebar Refinement */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0 !important;
        box-shadow: 2px 0 10px rgba(0,0,0,0.02);
    }
    [data-testid="stSidebar"] h3 {
        color: #6366F1 !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-weight: 700 !important;
        margin-top: 1.5rem !important;
    }

    /* Custom Input Fields */
    .stTextArea textarea {
        background-color: #FFFFFF !important;
        color: #1E293B !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        font-family: 'JetBrains Mono', monospace !important;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03) !important;
        font-size: 0.9rem !important;
    }
    .stTextArea textarea:focus {
        border-color: #6366F1 !important;
        box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.08) !important;
    }
    
    /* Cards (Result & Others) */
    .result-box {
        padding: 30px;
        border-radius: 16px;
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        color: #1E293B;
        line-height: 1.7;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.03), 0 2px 4px -1px rgba(0, 0, 0, 0.02);
        position: relative;
        overflow: hidden;
    }
    .result-box::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0; height: 4px;
        background: #6366F1;
        opacity: 0.8;
    }

    /* Metrics Cards */
    [data-testid="stMetric"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        padding: 16px 20px !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02) !important;
        transition: transform 0.2s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
    }
    [data-testid="stMetricLabel"] {
        color: #64748B !important;
        font-weight: 500 !important;
        font-size: 0.8rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    [data-testid="stMetricValue"] {
        color: #6366F1 !important;
        font-weight: 700 !important;
    }

    /* Buttons */
    .stButton > button {
        background: #6366F1 !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        padding: 0.75rem 2rem !important;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.25) !important;
        width: 100%;
        transition: all 0.2s ease !important;
        height: auto !important;
    }
    
    .stButton > button:hover {
        background: #4F46E5 !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.35) !important;
        transform: translateY(-1px);
    }

    /* Footer */
    .footer {
        margin-top: 5rem;
        padding: 2.5rem;
        border-top: 1px solid #E2E8F0;
        text-align: center;
        color: #94A3B8;
        font-size: 0.8rem;
    }
    </style>
    """, unsafe_allow_html=True)

# App Header (Professional Tech Look)
col_logo, col_title = st.columns([0.06, 0.94])
with col_logo:
    st.image("https://cdn-icons-png.flaticon.com/512/3208/3208726.png", width=46)
with col_title:
    st.markdown("<h1 style='margin:0; padding:0; color:#0F172A; font-size:1.75rem;'>FinPruner <span style='color:#6366F1;'>Pro</span></h1>", unsafe_allow_html=True)
    st.markdown("<p style='margin:-5px 0 0 0; padding:0; font-size:0.9rem; color:#64748B; font-weight:500;'>NEURAL TRANSCRIPT INTELLIGENCE ENGINE</p>", unsafe_allow_html=True)

# Sidebar Settings
with st.sidebar:
    st.markdown("### 🎚️ Parameters")
    pruning_strength = st.slider("Intensity", 0.0, 0.9, 0.5, 0.05, label_visibility="collapsed")
    
    st.markdown("---")
    st.markdown("### �️ System")
    tokenizer, base_model, pruner, sentiment_model, device = load_models()
    st.markdown(f"Engine: <span style='color:#6366F1;font-weight:700;'>{device.upper()}</span>", unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 🔑 API Gateway")
    gemini_key = st.text_input("Gemini API Key", type="password", help="Required for Neural Insight Analysis")
    
    st.markdown("---")
    st.markdown("### 🔬 Specs")
    with st.expander("Model Configuration", expanded=False):
        st.markdown("""
        - **Source**: DistilBERT Base
        - **Architecture**: Neural Ranker + MLP
        - **Protocol**: Local Inference
        """)

# Layout
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 📥 Input Transcript")
    input_text = st.text_area("Paste financial content:", height=400, 
                             placeholder="e.g. Apple reported Q3 revenue of $81.2 billion, up 8% YOY. EPS came in at $1.26...",
                             label_visibility="collapsed")
    
    if st.button("🚀 Process & Prune", use_container_width=True):
        if not input_text.strip():
            st.warning("Please enter some text first.")
        else:
            with st.spinner("🧠 AI is analyzing importance..."):
                start_time = time.time()
                pruned_out, count_in, count_out, heatmap, trend = process_text_in_chunks(input_text, tokenizer, base_model, pruner, device, pruning_strength)
                sent_in_label, sent_in_score = get_sentiment(input_text, sentiment_model)
                sent_out_label, sent_out_score = get_sentiment(pruned_out, sentiment_model)
                end_time = time.time()
                
                st.session_state['pruned_text'] = pruned_out
                st.session_state['heatmap_html'] = render_heatmap(heatmap)
                st.session_state['importance_trend'] = trend
                st.session_state['sentiment'] = {
                    "orig": (sent_in_label, sent_in_score),
                    "pruned": (sent_out_label, sent_out_score)
                }
                st.session_state['stats'] = {
                    "in": count_in,
                    "out": count_out,
                    "saved": 100 * (1 - count_out/count_in),
                    "time": end_time - start_time
                }
                st.session_state['hard_data'] = extract_financial_data(input_text)

with col2:
    st.markdown("### 📤 Pruned Result")
    if 'pruned_text' in st.session_state:
        st.markdown(f'<div class="result-box">{st.session_state["pruned_text"]}</div>', unsafe_allow_html=True)
        
        st.markdown("#### 📊 Processing Metrics")
        s = st.session_state['stats']
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Input Tokens", s["in"])
        m_col2.metric("Output Tokens", s["out"])
        m_col3.metric("Reduction", f"{s['saved']:.1f}%")

        st.markdown("#### 📝 Export Results")
        exp_col1, exp_col2 = st.columns(2)
        exp_col1.download_button("📄 Download .txt", st.session_state["pruned_text"], "pruned.txt", "text/plain", use_container_width=True)
        
        csv = pd.DataFrame([{"original": input_text, "pruned": st.session_state["pruned_text"]}]).to_csv(index=False).encode('utf-8')
        exp_col2.download_button("📊 Download .csv", csv, "pruned.csv", "text/csv", use_container_width=True)
        
        st.success(f"Analysis complete in {s['time']:.2f}s")
    else:
        st.info("Results will appear here after processing.")

# Metrics & Heatmap Section
if 'pruned_text' in st.session_state:
    st.markdown("---")
    low_col1, low_col2 = st.columns([1, 2], gap="medium")
    
    with low_col1:
        st.markdown("### 📋 Financial Data Extraction")
        if not st.session_state['hard_data'].empty:
            st.dataframe(st.session_state['hard_data'], use_container_width=True, hide_index=True)
        else:
            st.write("No specific financial entities detected.")
            
        st.markdown("### 🎭 Sentiment Health")
        sent = st.session_state['sentiment']
        st.write(f"Original: `{sent['orig'][0]}` ({sent['orig'][1]:.2f})")
        st.write(f"Pruned: `{sent['pruned'][0]}` ({sent['pruned'][1]:.2f})")

    with low_col2:
        st.markdown("### 🔥 Importance Heatmap")
        st.markdown(st.session_state['heatmap_html'], unsafe_allow_html=True)
        st.caption("Green highlight: Preserved by AI. Strikethrough: Redundant content removed.")

    st.markdown("---")
    st.markdown("### 📸 Information Density Profile")
    chart_df = pd.DataFrame(st.session_state['importance_trend'], columns=["Density Score"])
    st.area_chart(chart_df, use_container_width=True, color="#3B82F6")

    # Feature: Neural Insight Analysis
    st.markdown("---")
    st.markdown("### 🧠 Neural Rationale & Analysis")
    st.info("The following insight is generated by LLM local LLAMA 3.2 based on the specific tokens pruned vs. kept in this session.")
    
    if st.button("✨ Generate Neural Insight", use_container_width=True):
        with st.spinner("Decoding pruning rationale..."):
            analysis = generate_llm_analysis(input_text, st.session_state['pruned_text'], gemini_key)
            st.session_state['ai_analysis'] = analysis
            
    if 'ai_analysis' in st.session_state:
        st.markdown(f"""
        <div style="background-color: #FFFFFF; padding: 28px; border-radius: 16px; border: 1px solid #E2E8F0; box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.04); margin-top: 30px; position: relative; overflow: hidden;">
            <div style="position: absolute; top: 0; left: 0; right: 0; height: 5px; background: #6366F1;"></div>
            <div style="color: #6366F1; font-weight: 700; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 20px; display: flex; align-items: center; gap: 8px;">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
                Neural Intelligence Report
            </div>
            <div class="ai-report-content" style="color: #1E293B; line-height: 1.7; font-size: 0.92rem;">
                {st.session_state['ai_analysis']}
            </div>
        </div>
        <style>
            .ai-report-content h3 {{ 
                font-size: 1.05rem !important; 
                margin: 24px 0 12px 0 !important; 
                color: #0F172A !important; 
                font-weight: 700 !important;
                display: flex;
                align-items: center;
                gap: 8px;
            }}
            .ai-report-content ul {{ padding-left: 5px !important; margin-bottom: 15px !important; }}
            .ai-report-content li {{ 
                color: #475569 !important; 
                font-size: 0.9rem !important; 
                margin-bottom: 8px !important; 
                list-style-type: none !important; 
                position: relative;
                padding-left: 24px;
            }}
            .ai-report-content li::before {{ 
                content: ""; 
                position: absolute; 
                left: 0; 
                top: 8px; 
                width: 7px; 
                height: 7px; 
                background: #6366F1; 
                border-radius: 2px;
                opacity: 0.7;
            }}
        </style>
        """, unsafe_allow_html=True)

# Footer
st.markdown("""
    <div class="footer">
        <p>FinPruner Pro v1.2.0 • Powered by DistilBERT & Neural Importance Ranking • SEC-Compliant Data Retention Protocols</p>
        <p style="margin-top: 5px; opacity: 0.5;">© 2026 AIML Lab. All rights reserved.</p>
    </div>
    """, unsafe_allow_html=True)
