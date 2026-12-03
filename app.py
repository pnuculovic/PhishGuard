import html
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import io
from features import extract_features

st.set_page_config(page_title="PhishGuard", page_icon="🛡️", layout="centered")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 820px;}
.hero {text-align: center; padding: 1rem 0 0.5rem 0;}
.hero h1 {font-size: 2.8rem; margin-bottom: 0.2rem;}
.hero p {color: #9aa4b2; font-size: 1.05rem;}
.result-card {border-radius: 14px; padding: 1.3rem 1.6rem; margin: 1rem 0 0.6rem 0;}
.result-phish {background: rgba(214,39,40,0.12); border: 1px solid #d62728;}
.result-safe {background: rgba(44,160,44,0.12); border: 1px solid #2ca02c;}
.result-title {font-size: 1.8rem; font-weight: 700; margin: 0;}
.result-sub {color: #c9d1d9; margin: 0.3rem 0 0 0; word-break: break-all; font-size: 0.95rem;}
.reason {background: #1A1D24; border-radius: 10px; padding: 0.7rem 1rem; margin-bottom: 0.5rem;}
.muted {color: #9aa4b2;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model = joblib.load("phishguard_model.pkl")
    explainer = shap.TreeExplainer(model)
    return model, explainer

model, explainer = load_model()

FRIENDLY = {
    "URLLength": "URL length",
    "DomainLength": "Domain length",
    "IsDomainIP": "Uses an IP address instead of a name",
    "NoOfSubDomain": "Number of subdomains",
    "TLDLength": "Ending length (.com, .xyz, etc.)",
    "IsHTTPS": "Uses HTTPS",
    "NoOfLetters": "Number of letters",
    "LetterRatio": "Share of letters",
    "NoOfDigits": "Number of digits",
    "DigitRatio": "Share of digits",
    "NoOfSpecialChars": "Number of special characters",
    "SpecialCharRatio": "Share of special characters",
    "NoOfEquals": "Number of '=' signs",
    "NoOfQMarks": "Number of '?' signs",
    "NoOfAmpersands": "Number of '&' signs",
    "NoOfHyphens": "Hyphens in the domain",
    "NoOfDots": "Number of dots",
    "HasAtSymbol": "Contains '@'",
    "PathLength": "Path length",
}

def fmt(v):
    return int(v) if float(v).is_integer() else round(float(v), 2)

def analyze(url):
    feats = pd.DataFrame([extract_features(url)])
    phish_prob = float(model.predict_proba(feats)[0][0])   # class 0 = phishing
    shap_vals = explainer.shap_values(feats)[0]
    return feats, phish_prob, shap_vals

with st.sidebar:
    st.header("About PhishGuard")
    st.write("PhishGuard checks whether a link is likely a phishing scam, "
             "and explains **why** using SHAP.")
    st.markdown("**How it works**")
    st.markdown("1. Extracts 19 features from the URL\n"
                "2. XGBoost predicts phishing or safe\n"
                "3. SHAP shows which features drove the decision")
    st.markdown("**Model results (test set)**")
    st.markdown("- Accuracy: 96.7%\n- Precision: 98.4%\n- Recall: 93.8%\n- F1: 96.0%")
    st.caption("Trained on the PhiUSIIL Phishing URL Dataset (UCI). For educational use.")

st.markdown('<div class="hero"><h1>🛡️ PhishGuard</h1>'
            '<p>Explainable machine learning for detecting phishing URLs</p></div>',
            unsafe_allow_html=True)

m1, m2, m3 = st.columns(3)
m1.metric("Model", "XGBoost")
m2.metric("Accuracy", "96.7%")
m3.metric("Dataset", "235,795 URLs")

st.write("")
tab1, tab2 = st.tabs(["🔍 Check a URL", "📋 Check many URLs"])

with tab1:
    c1, c2 = st.columns(2)
    if c1.button("Try a safe example", use_container_width=True):
        st.session_state.url = "https://www.wikipedia.org"
    if c2.button("Try a phishing example", use_container_width=True):
        st.session_state.url = "http://secure-login-paypal.com.verify-account-8823.xyz/signin?id=99381"

    url = st.text_input("Enter a URL", key="url", placeholder="https://example.com")

    if st.button("Check URL", type="primary", use_container_width=True) and url:
        feats, p, sv = analyze(url)

        if p >= 0.5:
            css, title, conf = "result-phish", "⚠️ Phishing", p
        else:
            css, title, conf = "result-safe", "✅ Safe", 1 - p

        st.markdown(f'<div class="result-card {css}">'
                    f'<p class="result-title">{title}</p>'
                    f'<p class="result-sub">{html.escape(url)}</p></div>',
                    unsafe_allow_html=True)
        st.progress(conf, text=f"Confidence: {conf:.0%}")

        st.subheader("Why?")
        contrib = pd.DataFrame({"Feature": feats.columns,
                                "Value": feats.iloc[0].values,
                                "Impact": sv})
        top = contrib.reindex(contrib["Impact"].abs().sort_values(ascending=False).index).head(5)

        for _, r in top.iterrows():
            toward_phish = r["Impact"] < 0
            icon = "🔴" if toward_phish else "🟢"
            label = "phishing" if toward_phish else "safe"
            st.markdown(f'<div class="reason">{icon} <b>{FRIENDLY[r["Feature"]]}</b>: '
                        f'{fmt(r["Value"])} <span class="muted">→ pushed toward {label}</span></div>',
                        unsafe_allow_html=True)

        top_sorted = top.iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 3.2))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        colors = ["#d62728" if v < 0 else "#2ca02c" for v in top_sorted["Impact"]]
        bars = ax.barh([FRIENDLY[f] for f in top_sorted["Feature"]], top_sorted["Impact"], color=colors)
        ax.bar_label(bars, labels=[f"{v:+.2f}" for v in top_sorted["Impact"]],
                     padding=4, color="#c9d1d9", fontsize=9)
        ax.margins(x=0.15)
        ax.axvline(0, color="#888", lw=0.8)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#555")
        ax.tick_params(colors="#c9d1d9")
        ax.set_xlabel("← Phishing          Impact          Safe →", color="#c9d1d9")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", transparent=True, dpi=200, bbox_inches="tight")
        plt.close(fig)
        st.image(buf)

        with st.expander("See all 19 features for this URL"):
            st.dataframe(feats.T.rename(columns={0: "Value"}), use_container_width=True)

with tab2:
    text = st.text_area("Paste URLs (one per line)", height=160,
                        placeholder="https://www.google.com\nhttp://login-verify-account123.xyz/signin")

    if st.button("Check all", type="primary", use_container_width=True) and text.strip():
        urls = [u.strip() for u in text.splitlines() if u.strip()]
        X = pd.DataFrame([extract_features(u) for u in urls])
        probs = model.predict_proba(X)[:, 0]

        out = pd.DataFrame({
            "URL": urls,
            "Result": ["⚠️ Phishing" if p >= 0.5 else "✅ Safe" for p in probs],
            "Phishing Probability": [f"{p:.0%}" for p in probs],
        })

        n_phish = int((probs >= 0.5).sum())
        s1, s2, s3 = st.columns(3)
        s1.metric("URLs checked", len(urls))
        s2.metric("Phishing", n_phish)
        s3.metric("Safe", len(urls) - n_phish)

        st.dataframe(out, use_container_width=True, hide_index=True)
        st.download_button("Download results (CSV)", out.to_csv(index=False),
                           "phishguard_results.csv", "text/csv", use_container_width=True)

st.divider()