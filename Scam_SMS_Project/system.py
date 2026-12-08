# ==============================================
# PHILIPPINE SCAM SMS DETECTION — UPGRADED VERSION
# With Analytics, Visualizations & Model Comparison
# ==============================================

import pandas as pd
import streamlit as st
import re
import string
import os
from collections import Counter
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# --------------------------
# PAGE CONFIG
# --------------------------
st.set_page_config(page_title="PH Scam SMS Detector", page_icon="📱", layout="wide")

# --------------------------
# KEYWORD LISTS
# --------------------------
SCAM_KEYWORDS = {
    'won', 'prize', 'award', 'claim', 'congrats', 'congratulations',
    'urgent', 'expire', 'verify', 'account', 'suspended', 'blocked',
    'click', 'link', 'login', 'password', 'confirm', 'update',
    'lottery', 'jackpot', 'cash', 'money', 'load', 'recharge',
    'free', 'gift', 'reward', 'selected', 'winner', 'draw',
    'gcash', 'paymaya', 'bank', 'transfer', 'send', 'otp',
    'code', 'pin', 'share', 'limited time', 'exclusive',
    'offer', 'promo', 'deal', 'guaranteed', 'refund', 'delivery',
    'package', 'parcel', 'invoice', 'payment', 'due', 'debt',
    'suspicious', 'activity', 'security', 'alert', 'notice'
}

SAFE_KEYWORDS = {
    'love', 'school', 'tomorrow', 'today', 'meeting', 'see you',
    'thank', 'thanks', 'help', 'happy', 'birthday', 'god bless',
    'delivered', 'cancelled', 'submit', 'assignment', 'class',
    'morning', 'afternoon', 'evening', 'wait', 'where are you',
    'dinner', 'lunch', 'eat', 'good luck', 'exam', 'homework',
    'friend', 'family', 'call me', 'text', 'message', 'later',
    'weekend', 'holiday', 'vacation', 'party', 'celebrate',
    'how are you', 'good morning', 'good night', 'take care'
}

# --------------------------
# TEXT CLEANING
# --------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text

# --------------------------
# HYBRID DETECTION
# --------------------------
def hybrid_detection(text, model, vectorizer):
    text_lower = text.lower()
    scam_count = sum(1 for kw in SCAM_KEYWORDS if kw in text_lower)
    safe_count = sum(1 for kw in SAFE_KEYWORDS if kw in text_lower)
    
    if safe_count >= 1 and scam_count == 0:
        return False, 95.0
    if scam_count >= 1 and safe_count == 0:
        return True, 92.0
    
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    proba = model.predict_proba(vec)[0]
    is_scam = proba[1] > 0.60
    confidence = max(proba) * 100
    return is_scam, confidence

# --------------------------
# FILE PATHS
# --------------------------
ORIGINAL_DATA = "SPAM_SMS.csv"
COLLECTED_DATA = "collected_messages.csv"

# --------------------------
# LOAD ALL DATA
# --------------------------
def load_all_data():
    df_original = pd.read_csv(ORIGINAL_DATA, encoding="utf-8")
    df_original['label'] = 1
    
    legit_samples = [
        "Hi see you at school tomorrow",
        "I love you take care always",
        "Good morning how are you doing",
        "Thanks so much for your help earlier",
        "Meeting at 3pm at the library",
        "Happy Birthday God bless you always",
        "Your order has been delivered thank you",
        "Class is cancelled for today sorry",
        "Please submit your assignment by 5pm",
        "See you on Monday morning bright and early",
        "Can we meet later at the canteen please",
        "Homework is due tomorrow morning don't forget",
        "Don't forget to bring your ID card",
        "Happy Anniversary my love miss you",
        "Where are you I'm waiting outside",
        "Dinner is ready come and eat now",
        "Good luck on your exam today you can do it",
        "Call me when you are free thanks",
        "How was your day today tell me all about it",
        "See you at the party this weekend can't wait",
        "Thank you for the gift I really love it",
        "Have a safe trip see you soon",
        "I'm on my way be there in 10 minutes",
        "Did you sleep well last night",
        "Congratulations on your graduation so proud of you"
    ]
    df_legit = pd.DataFrame({'text': legit_samples, 'label': 0})
    
    df_collected = pd.DataFrame()
    if os.path.exists(COLLECTED_DATA):
        df_collected = pd.read_csv(COLLECTED_DATA)
    
    all_frames = [df_original[['text', 'label']], df_legit]
    if not df_collected.empty:
        all_frames.append(df_collected[['text', 'label']])
    
    combined = pd.concat(all_frames, ignore_index=True)
    combined['clean_text'] = combined['text'].apply(clean_text)
    
    return combined, len(df_original), len(df_collected) if not df_collected.empty else 0

# --------------------------
# SAVE MESSAGE
# --------------------------
def save_message(text, prediction_label, confidence):
    new_entry = pd.DataFrame({
        'text': [text],
        'label': [prediction_label],
        'confidence': [confidence],
        'timestamp': [pd.Timestamp.now()]
    })
    if os.path.exists(COLLECTED_DATA):
        df = pd.read_csv(COLLECTED_DATA)
        df = pd.concat([df, new_entry], ignore_index=True)
    else:
        df = new_entry
    df.to_csv(COLLECTED_DATA, index=False)
    return len(df)

# --------------------------
# TRAIN ALL MODELS
# --------------------------
def train_models():
    df, original_count, collected_count = load_all_data()
    
    X = df['clean_text']
    y = df['label']
    
    vectorizer = TfidfVectorizer(stop_words='english', max_features=3000, ngram_range=(1,2))
    X_vec = vectorizer.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.25, random_state=42, stratify=y
    )
    
    # Model 1: Logistic Regression
    model_lr = LogisticRegression(max_iter=500, random_state=42)
    model_lr.fit(X_train, y_train)
    acc_lr = accuracy_score(y_test, model_lr.predict(X_test)) * 100
    
    # Model 2: Naive Bayes
    model_nb = MultinomialNB()
    model_nb.fit(X_train, y_train)
    acc_nb = accuracy_score(y_test, model_nb.predict(X_test)) * 100
    
    # Use better model for detection
    best_model = model_lr if acc_lr >= acc_nb else model_nb
    best_acc = max(acc_lr, acc_nb)
    
    return best_model, vectorizer, best_acc, df, original_count, collected_count, model_lr, acc_lr, model_nb, acc_nb

# --------------------------
# GET TOP WORDS
# --------------------------
def get_top_scam_words(df, n=15):
    scam_texts = df[df['label'] == 1]['clean_text']
    all_words = ' '.join(scam_texts).split()
    scam_common = [w for w in all_words if len(w) > 2]
    return Counter(scam_common).most_common(n)

# --------------------------
# MAIN APP
# --------------------------
st.title("📱 Philippine Scam SMS Detection System")
st.markdown("### Machine Learning + Continuous Data Collection + Analytics")
st.divider()

# Load everything
with st.spinner("🔄 Loading system and training models..."):
    model, vectorizer, acc, df_data, orig_cnt, collect_cnt, model_lr, acc_lr, model_nb, acc_nb = train_models()

# ===== DASHBOARD ROW 1: KEY METRICS =====
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("📂 Original Data", orig_cnt)
with col2:
    st.metric("👥 User Collected", collect_cnt)
with col3:
    st.metric("📊 Total Dataset", len(df_data))
with col4:
    st.metric("🎯 Best Accuracy", f"{acc:.1f}%")

st.divider()

# ===== TABS: DETECT | ANALYTICS | MODELS =====
tab1, tab2, tab3 = st.tabs(["🔍 Detect Message", "📊 Data Analytics", "🧠 Model Comparison"])

# ========== TAB 1: DETECTION ==========
with tab1:
    st.subheader("✍️ Enter SMS Message to Check")
    user_msg = st.text_area(
        "Paste the message here:",
        height=150,
        placeholder="Example: Congratulations! You won ₱50,000 — click here to claim..."
    )
    
    if st.button("🔍 Check & Save Message", type="primary"):
        if not user_msg.strip():
            st.warning("⚠️ Please enter a message first!")
        else:
            with st.spinner("🔄 Analyzing message..."):
                is_scam, confidence = hybrid_detection(user_msg, model, vectorizer)
                pred_label = 1 if is_scam else 0
                new_total = save_message(user_msg, pred_label, confidence)
            
            st.divider()
            
            if is_scam:
                st.error("⚠️ **SCAM DETECTED!**")
                st.metric("Confidence", f"{confidence:.1f}%")
                st.warning("🚨 Do NOT click links, send money, or share OTP/PIN/personal info!")
            else:
                st.success("✅ **MESSAGE APPEARS SAFE**")
                st.metric("Confidence", f"{confidence:.1f}%")
                st.info("💡 No scam indicators detected — always stay vigilant though!")
            
            st.success(f"💾 Message Saved! Dataset now has {new_total + orig_cnt} total messages")

# ========== TAB 2: ANALYTICS ==========
with tab2:
    st.subheader("📊 Dataset Analytics")
    
    col_a, col_b = st.columns(2)
    
    # PIE CHART
    with col_a:
        st.markdown("#### 🥧 Message Distribution")
        scam_count = len(df_data[df_data['label'] == 1])
        legit_count = len(df_data[df_data['label'] == 0])
        
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        colors = ['#ff6b6b', '#4ecdc4']
        ax1.pie(
            [scam_count, legit_count],
            labels=['Scam', 'Legit'],
            autopct='%1.1f%%',
            colors=colors,
            shadow=True,
            startangle=90
        )
        ax1.axis('equal')
        st.pyplot(fig1)
    
    # TOP WORDS BAR CHART
    with col_b:
        st.markdown("#### 🔤 Top Scam Keywords")
        top_words = get_top_scam_words(df_data, 10)
        words = [w[0] for w in top_words]
        counts = [w[1] for w in top_words]
        
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        ax2.barh(words, counts, color='#ff6b6b')
        ax2.set_xlabel('Frequency')
        ax2.set_ylabel('Keywords')
        ax2.invert_yaxis()
        st.pyplot(fig2)
    
    # WORD CLOUD
    st.markdown("#### ☁️ Word Cloud — Scam Message Patterns")
    scam_texts = ' '.join(df_data[df_data['label'] == 1]['clean_text'])
    if scam_texts.strip():
        wc = WordCloud(width=800, height=300, background_color='white', colormap='Reds').generate(scam_texts)
        fig3, ax3 = plt.subplots(figsize=(10, 3))
        ax3.imshow(wc, interpolation='bilinear')
        ax3.axis('off')
        st.pyplot(fig3)
    
    st.info("💡 These visualizations help identify scam patterns — the more data collected, the more accurate our analysis becomes!")

# ========== TAB 3: MODEL COMPARISON ==========
with tab3:
    st.subheader("🧠 Algorithm Performance Comparison")
    
    col_x, col_y = st.columns(2)
    
    with col_x:
        st.markdown("#### Logistic Regression")
        st.metric("Accuracy", f"{acc_lr:.1f}%")
        st.info("Good for binary classification, interpretable results")
    
    with col_y:
        st.markdown("#### Naive Bayes")
        st.metric("Accuracy", f"{acc_nb:.1f}%")
        st.info("Fast, works well with text data")
    
    st.markdown("---")
    st.success(f"🏆 Selected Model: **{'Logistic Regression' if acc_lr >= acc_nb else 'Naive Bayes'}** with {acc:.1f}% accuracy")
    
    st.info("""
    💡 **Research Note:** Different algorithms perform better on different data types. 
    By comparing both, we ensure we're using the most reliable approach for Philippine scam message detection.
    As our dataset grows, we can also test more advanced models like SVM, Random Forest, or even deep learning approaches.
    """)

st.divider()
st.caption("Built for Computer Engineering Project — Data grows as you use it | Final Version")
