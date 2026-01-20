import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, pipeline
import numpy as np
import re
import time
import pandas as pd
import io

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
            embeds = base_model(tensor_chunk).last_hidden_state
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

def render_heatmap(heatmap_data):
    html = '<div style="font-family: monospace; line-height: 2; background: #0e1117; padding: 20px; border-radius: 10px; border: 1px solid #333;">'
    for item in heatmap_data:
        tok = item['token'].replace("##", "")
        # Color: Green for kept, Gray/Red for pruned
        if item['kept']:
            color = f"rgba(0, 255, 127, {0.3 + 0.7*item['score']})"
            html += f'<span style="background-color: {color}; color: white; padding: 2px 4px; margin: 2px; border-radius: 4px; border: 1px solid rgba(255,255,255,0.1);">{tok}</span>'
        else:
            html += f'<span style="color: #555; text-decoration: line-through; margin: 2px; font-size: 0.9em;">{tok}</span>'
    html += '</div>'
    return html

# =============================================================================
# 4. STREAMLIT UI
# =============================================================================

st.set_page_config(page_title="Financial Token Pruner", layout="wide")

st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stTextArea textarea {
        background-color: #ffffff;
        color: #000000;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #ffffff;
        border: 1px solid #30363d;
        color: #000000;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("📉 AI Financial Transcript Pruner")
st.markdown("Optimize your financial transcripts by removing less informative phrases while preserving key data points, numbers, and entities.")

# Sidebar Settings
st.sidebar.header("Pruning Controls")
pruning_strength = st.sidebar.slider("Pruning Intensity", 0.0, 0.9, 0.5, 0.05, 
                                    help="Higher value prunes more text.")

st.sidebar.markdown("---")
st.sidebar.subheader("Model Status")
tokenizer, base_model, pruner, sentiment_model, device = load_models()

# Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Input Transcript")
    input_text = st.text_area("Paste the financial text here:", height=400, 
                             placeholder="e.g. Apple reported Q3 revenue of $81.2 billion, up 8% YOY. EPS came in at $1.26...")
    
    if st.button("🚀 Prune Text", use_container_width=True):
        if not input_text.strip():
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Analyzing importance & sentiment..."):
                start_time = time.time()
                pruned_out, count_in, count_out, heatmap, trend = process_text_in_chunks(input_text, tokenizer, base_model, pruner, device, pruning_strength)
                
                # Sentiment Mapping (Feature 1)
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
                # Feature: Hard Data Recap
                st.session_state['hard_data'] = extract_financial_data(input_text)

with col2:
    st.subheader("Pruned Result")
    if 'pruned_text' in st.session_state:
        st.markdown(f'<div class="result-box">{st.session_state["pruned_text"]}</div>', unsafe_allow_html=True)
        
        # Export functionality (Feature 4)
        st.markdown("### 📝 Export")
        exp_col1, exp_col2 = st.columns(2)
        
        # Text Export
        exp_col1.download_button(
            label="📄 Download Text",
            data=st.session_state["pruned_text"],
            file_name="pruned_transcript.txt",
            mime="text/plain",
        )
        
        # CSV Export
        df = pd.DataFrame([{"original": input_text, "pruned": st.session_state["pruned_text"]}])
        csv = df.to_csv(index=False).encode('utf-8')
        exp_col2.download_button(
            label="📊 Download CSV",
            data=csv,
            file_name="pruned_transcript.csv",
            mime="text/csv",
        )

        st.markdown("### 📊 Metrics")
        s = st.session_state['stats']
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Original Tokens", s["in"])
        m_col2.metric("Pruned Tokens", s["out"])
        m_col3.metric("Compression", f"{s['saved']:.1f}%")

        # Sentiment Display (Feature 1)
        st.markdown("### 🎭 Sentiment Preservation")
        sent = st.session_state['sentiment']
        sc1, sc2 = st.columns(2)
        sc1.write(f"Original: **{sent['orig'][0]}** ({sent['orig'][1]:.2f})")
        sc2.write(f"Pruned: **{sent['pruned'][0]}** ({sent['pruned'][1]:.2f})")
        
        st.info(f"Processed in {s['time']:.2f} seconds")

        # Feature: Hard Data Table
        if not st.session_state['hard_data'].empty:
            st.markdown("### 📋 Hard Data Recap")
            st.dataframe(st.session_state['hard_data'], use_container_width=True, hide_index=True)
    else:
        st.info("Input text and click 'Prune Text' to see results.")

# Extra features section
st.markdown("---")
st.subheader("💡 Pro Tips")
expander = st.expander("How does it work?")
expander.write("""
- **AI-Driven**: Uses DistilBERT embeddings passed through a custom Multi-Layer Perceptron (MLP) trained to rank token importance.
- **Sentiment Preservation**: We check the sentiment before and after pruning to ensure the message tone remains intact.
- **Financial Guardrails**: Uses regex and keyword heuristics to ensure 'Must-Keep' items like dollar amounts, tickers, and percentages are never lost.
""")

st.subheader("🔥 Importance Heatmap")
if 'heatmap_html' in st.session_state:
    st.markdown("This map shows which tokens were preserved (green) and which were pruned (strikethrough). Darker green indicates higher AI-assigned importance.")
    st.markdown(st.session_state['heatmap_html'], unsafe_allow_html=True)

st.subheader("📸 Information Volatility Map")
if 'importance_trend' in st.session_state:
    st.markdown("This chart tracks the AI's **Information Density** across the transcript. **Peaks** represent data-heavy sections (numbers, metrics, guidance), while **Valleys** indicate conversational fluff.")
    chart_df = pd.DataFrame(st.session_state['importance_trend'], columns=["Information Density"])
    st.area_chart(chart_df, use_container_width=True)
