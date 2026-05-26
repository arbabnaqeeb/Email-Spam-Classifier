import streamlit as st
import pickle
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
sw = stopwords.words('english')
# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Spam Detector",
    page_icon="📩",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.main {
    padding-top: 2rem;
}

.stTextArea textarea {
    font-size: 18px;
}

.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ---------------- NLP SETUP ----------------
ps = PorterStemmer()
sw = stopwords.words('english')


# ---------------- TEXT PREPROCESSING ----------------
def transform_text(text):

    text = text.lower()

    text = nltk.word_tokenize(text)

    y = []

    # Remove special characters
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    # Remove stopwords
    for i in text:
        if i not in sw and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    # Stemming
    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)


# ---------------- HEADER ----------------
st.markdown(
    "<h1 style='text-align:center;'>📩 Spam Message Detector</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; font-size:18px;'>Detect whether a message is Spam or Not Spam using Machine Learning</p>",
    unsafe_allow_html=True
)

st.write("")


# ---------------- INPUT ----------------
input_msg = st.text_area(
    "Enter your message",
    height=180,
    placeholder="Type your SMS or Email here..."
)


# ---------------- BUTTON ----------------
if st.button("🚀 Predict"):

    if input_msg.strip() == "":
        st.warning("Please enter a message.")

    else:

        with st.spinner("Analyzing..."):

            # preprocess
            transformed_msg = transform_text(input_msg)

            # vectorize
            vectorized_input = vectorizer.transform([transformed_msg])

            # prediction
            result = model.predict(vectorized_input)

            # probability
            try:
                prob = model.predict_proba(vectorized_input)

                spam_prob = prob[0][1] * 100
                ham_prob = prob[0][0] * 100

            except:
                spam_prob = None

        st.write("")

        # ---------------- RESULT ----------------
        if result[0] == 1:

            st.markdown(
                f"""
                <div class="result-box" style="background-color:#ffdddd; color:#cc0000;">
                🚨 Spam Message
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                f"""
                <div class="result-box" style="background-color:#ddffdd; color:#006600;">
                ✅ Not Spam
                </div>
                """,
                unsafe_allow_html=True
            )

        st.write("")

        # ---------------- CONFIDENCE ----------------
        if spam_prob is not None:

            st.subheader("Confidence Score")

            st.progress(int(max(spam_prob, ham_prob)))

            st.write(f"📛 Spam Probability: {spam_prob:.2f}%")
            st.write(f"📩 Ham Probability: {ham_prob:.2f}%")

# ---------------- FOOTER ----------------
st.markdown("---")

st.markdown(
    "<p style='text-align:center;'>Built with ❤️ by Raja Arbab Naqeeb</p>",
    unsafe_allow_html=True
)
