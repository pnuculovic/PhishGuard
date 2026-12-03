import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from features import extract_features

st.set_page_config(page_title="PhishGuard", page_icon="🛡️", layout="centered")

@st.cache_resource
def load_model():
    model = joblib.load("phishguard_model.pkl")
    explainer = shap.TreeExplainer(model)
    return model, explainer

model, explainer = load_model()

FRIENDLY = {
    "URLLength": "URL length",
    "DomainLength": "Domain Length",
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
    phish_prob = model.predict_proba(feats)[0][0]
    shap_vals = explainer.shap_values(feats)[0]
    return feats, phish_prob, shap_vals

st.title("🛡️ PhishGuard")
st.caption("Explainable phishing URL detection using machine learning")

tab1, tab2 = st.tabs(["Check a URL", "Check many URLs"])

with tab1:
    c1, c2 = st.columns(2)
    if c1.button("Try a safe example"):
        st.session_state.url = "https://www.wikipedia.org"
    if c2.button("Try a phishing example"):
        st.session_state.url = "http://secure-login-paypal.com.verify-account-8823.xyz/signin?id=99381"

    url = st.text_input("Enter a URL", key="url", placeholder="https://example.com")

    if st.button("Check URL", type="primary") and url:
        feats, p, sv = analyze(url)

        if p >= 0.5:
            st.error(f"⚠️ **PHISHING**: {p:.0%} confidence")
        else:
            st.success(f"✅ **SAFE**: {1 - p:.0%} confidence")

        st.subheader("Why?")
        contrib = pd.DataFrame({
            "Feature": feats.columns,
            "Value": feats.iloc[0].values,
            "Impact": sv
        })
        top = contrib.reindex(contrib["Impact"].abs().sort_values(ascending=False).index).head(5)

        for _, r in top.iterrows():
            direction = "🔴 pushed toward **phishing**" if r["Impact"] < 0 else "🟢 pushed toward **safe**"
            st.markdown(f"- **{FRIENDLY[r['Feature']]}** = {fmt(r['Value'])} → {direction}")

        top_sorted = top.iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 3.5))
        colors = ["#d62728" if v < 0 else "#2ca02c" for v in top_sorted["Impact"]]
        ax.barh([FRIENDLY[f] for f in top_sorted["Feature"]], top_sorted["Impact"], color=colors)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("← Phishing          Impact          Safe →")
        st.pyplot(fig)

        with st.expander("See all features for this URL"):
            st.dataframe(feats.T.rename(columns={0: "Value"}))

with tab2:
    text = st.text_area("Paste URLs (one per line)", height=150)

    if st.button("Check all") and text.strip():
        urls = [u.strip() for u in text.splitlines() if u.strip()]
        X = pd.DataFrame([extract_features(u) for u in urls])
        probs = model.predict_proba(X)[:, 0]

        out = pd.DataFrame({
            "URL": urls,
            "Result": ["Phishing" if p >= 0.5 else "Safe" for p in probs],
            "Phishing Probability": [f"{p:.0%}" for p in probs],
        })
        st.dataframe(out, use_container_width=True)
        st.download_button("Download results (CSV)", out.to_csv(index=False),
                           "phishguard_results.csv", "text/csv")

st.divider()
st.caption("Model: XGBoost trained on the PhiUSIIL Phishing URL Dataset (UCI). For educational use.")