import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

# Load resources
port_stem = PorterStemmer()
vector_form = pickle.load(open('vector.pkl', 'rb'))
load_model = pickle.load(open('model.pkl', 'rb'))

# Preprocessing
def stemming(content):
    con = re.sub('[^a-zA-Z]', ' ', content)
    con = con.lower()
    con = con.split()
    con = [port_stem.stem(word) for word in con if not word in stopwords.words('english')]
    con = ' '.join(con)
    return con

def fake_news(news):
    news = stemming(news)
    input_data = [news]
    vector_form1 = vector_form.transform(input_data)
    prediction = load_model.predict(vector_form1)
    return prediction

# --- Streamlit UI ---
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

st.markdown(
    """
    <style>
        .main-title {
            text-align: center;
            font-size: 38px;
            font-weight: 700;
            color: #2c3e50;
            margin-bottom: 10px;
        }
        .subtitle {
            text-align: center;
            font-size: 18px;
            color: #7f8c8d;
            margin-bottom: 30px;
        }
        .result-box {
            padding: 20px;
            border-radius: 12px;
            font-size: 20px;
            font-weight: bold;
            text-align: center;
        }
        .reliable {
            background-color: #d4edda;
            color: #155724;
        }
        .unreliable {
            background-color: #f8d7da;
            color: #721c24;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# Title & subtitle
st.markdown('<div class="main-title">📰 Fake News Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Classify news articles as Reliable ✅ or Unreliable ⚠️</div>', unsafe_allow_html=True)

# Input
sentence = st.text_area("✍️ Enter news content", height=200, placeholder="Paste or type the news article here...")

# Prediction button
if st.button("🔍 Analyze News", use_container_width=True):
    if sentence.strip() == "":
        st.error("⚠️ Please enter some text to analyze.")
    else:
        prediction_class = fake_news(sentence)

        if prediction_class == [0]:
            st.markdown('<div class="result-box reliable">✅ This news is Reliable</div>', unsafe_allow_html=True)
            st.balloons()
        else:
            st.markdown('<div class="result-box unreliable">⚠️ This news is Unreliable</div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.caption("⚡ Built with Streamlit & Machine Learning | Minimal & Clean Design")
