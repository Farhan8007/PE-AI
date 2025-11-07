import streamlit as st
import pandas as pd
import string
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.data import find

for pkg in ['stopwords', 'punkt']:
    try:
        find(f'corpora/{pkg}')
    except LookupError:
        nltk.download(pkg)
import streamlit as st
import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
#title
st.set_page_config(page_title="College Chatbot 1.O", page_icon="🎓", layout="centered")

#logo and clgname
import streamlit as st

col1, col2, col3 = st.columns([5, 2, 5])
with col2:
    st.image("Logo.png", width=150)

st.markdown(
    "<h1 style='text-align: center; color: #00BFFF; font-weight: bold;'>DYPCET CHATBOT</h1>",
    unsafe_allow_html=True
)
#stopwords
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = [t for t in nltk.word_tokenize(text) if t not in stop_words]
    return ' '.join(tokens)

@st.cache_data
def load_faq(csv_path='college_faq.csv'):
    df = pd.read_csv(csv_path)
    return df

@st.cache_resource
def build_model(faq_df):
    questions = faq_df['question'].apply(preprocess).tolist()
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(questions)
    return vectorizer, X

def get_response(user_input, faq_df, vectorizer, X, threshold=0.25):
    user_proc = preprocess(user_input)
    user_vec = vectorizer.transform([user_proc])
    sims = cosine_similarity(user_vec, X).flatten()
    best_idx = sims.argmax()
    best_score = sims[best_idx]
    if best_score < threshold:
        return None, best_score
    return faq_df.iloc[best_idx]['answer'], best_score

#Streamlit
st.set_page_config(page_title="College Chatbot 1.O", page_icon="🎓")

st.title("🎓 Chatbot Assistant")
st.write("Ask me anything about our college (e.g., timings, library, exams, etc.)")

faq_df = load_faq()
vectorizer, X = build_model(faq_df)

user_input = st.text_input("💬 Type your question:")
if user_input:
    answer, score = get_response(user_input, faq_df, vectorizer, X)
    if answer:
        st.success(f"**Chatbot:** {answer}")
        st.caption(f"Confidence: {score:.2f}")
    else:
        st.warning("Sorry, I don’t know that. You can contact the admin office or check spelling.")
