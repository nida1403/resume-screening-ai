import streamlit as st
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Resume Screening AI", layout="wide")
st.title("Resume Screening AI")

@st.cache_data
def load_data():
    df = pd.read_csv("resume_data.csv", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df = df.fillna("")
    return df

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_text(text):
    return clean_text(text)

def combine_features(row):
    candidate_text = " ".join([
        str(row.get("skills", "")),
        str(row.get("degree_names", "")),
        str(row.get("major_field_of_studies", "")),
        str(row.get("positions", "")),
        str(row.get("certification_skills", "")),
        str(row.get("responsibilities", ""))
    ])

    job_text = " ".join([
        str(row.get("job_position_name", "")),
        str(row.get("skills_required", "")),
        str(row.get("educationaL_requirements", "")),
        str(row.get("experiencere_requirement", ""))
    ])

    return candidate_text + " " + job_text

@st.cache_data
def prepare_features(df):
    df = df.copy()

    df["combined_text"] = df.apply(combine_features, axis=1)
    df["clean_text"] = df["combined_text"].apply(preprocess_text)

    df["matched_score"] = pd.to_numeric(df["matched_score"], errors="coerce")
    df = df.dropna(subset=["matched_score"])

    def label_score(score):
        if score >= 0.7:
            return "Good Fit"
        elif score >= 0.4:
            return "Average Fit"
        else:
            return "Low Fit"

    df["label"] = df["matched_score"].apply(label_score)
    return df

@st.cache_resource
def train_model(df):
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df["clean_text"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    return model, vectorizer, accuracy

def predict_match_with_confidence(resume_text, job_text, model, vectorizer):
    combined = preprocess_text(resume_text + " " + job_text)
    vec = vectorizer.transform([combined])

    prediction = model.predict(vec)[0]
    probabilities = model.predict_proba(vec)[0]
    class_names = model.classes_

    confidence_dict = {
        class_name: round(float(prob) * 100, 2)
        for class_name, prob in zip(class_names, probabilities)
    }

    fit_score = max(confidence_dict.values())
    return prediction, confidence_dict, fit_score

def get_keyword_overlap(resume_text, job_text):
    resume_words = set(preprocess_text(resume_text).split())
    job_words = set(preprocess_text(job_text).split())

    overlap = sorted(resume_words.intersection(job_words))

    weak_words = {
        "and", "or", "the", "a", "an", "in", "on", "at", "for", "to",
        "with", "of", "by", "is", "are", "was", "were", "be", "this",
        "that", "from", "as", "it", "will", "can", "should", "have", "has"
    }

    overlap = [word for word in overlap if word not in weak_words and len(word) > 2]
    return overlap[:30]

df = load_data()
st.success("Dataset loaded successfully")
st.write("Dataset shape:", df.shape)

df = prepare_features(df)
model, vectorizer, accuracy = train_model(df)
st.success(f"Model trained successfully! Accuracy: {accuracy:.2f}")

st.markdown("---")
st.subheader("Test Resume Matching")

resume_input = st.text_area("Paste Resume Text", height=220)
job_input = st.text_area("Paste Job Description", height=220)

if st.button("Evaluate Candidate"):
    if not resume_input.strip() or not job_input.strip():
        st.warning("Please enter both resume and job description.")
    else:
        result, confidence, fit_score = predict_match_with_confidence(
            resume_input, job_input, model, vectorizer
        )
        overlap = get_keyword_overlap(resume_input, job_input)

        st.markdown("---")
        st.subheader("Prediction Result")

        if result == "Good Fit":
            st.success(f"✅ {result}")
        elif result == "Average Fit":
            st.warning(f"⚠️ {result}")
        else:
            st.error(f"❌ {result}")

        st.write(f"**Fit Score:** {fit_score:.2f}%")
        st.progress(min(int(fit_score), 100))

        st.subheader("Confidence Scores")
        conf_df = pd.DataFrame(
            {
                "Category": list(confidence.keys()),
                "Confidence (%)": list(confidence.values())
            }
        ).sort_values("Confidence (%)", ascending=False)

        st.dataframe(conf_df, use_container_width=True)

        st.subheader("Matched Keywords")
        if overlap:
            st.write(", ".join(overlap))
        else:
            st.write("No strong keyword overlap found.")

        st.subheader("Quick Interpretation")
        if result == "Good Fit":
            st.write("The resume appears strongly aligned with the job description based on the learned patterns and shared terms.")
        elif result == "Average Fit":
            st.write("The resume shows partial alignment with the job description, but some important requirements may be missing or weakly represented.")
        else:
            st.write("The resume appears weakly aligned with the job description based on the current model.")