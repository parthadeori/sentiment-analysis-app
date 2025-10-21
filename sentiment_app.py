import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# ------------------------------
# 1️⃣ Load and prepare Sentiment data
# ------------------------------
# Example CSV: 'sentiment_data.csv' with columns 'review' and 'sentiment'
df = pd.read_csv('sentiment_data.csv')

# Handle missing data
df['review'] = df['review'].fillna('')

# Features and target
X = df['review']  # text input
y = df['sentiment']  # 0 = negative, 1 = positive

# Convert text to numeric features using simple Bag-of-Words
from sklearn.feature_extraction.text import CountVectorizer
vectorizer = CountVectorizer(stop_words='english')
X_vect = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_vect, y, test_size=0.2, random_state=42)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict on test set for accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# ------------------------------
# 2️⃣ Streamlit App
# ------------------------------
st.title("😊 Sentiment Analysis App")
st.subheader(f"Model Accuracy: {accuracy*100:.2f}%")

st.markdown("""
---
### 🧭 About This App

This app predicts the **sentiment of a text review** — whether it is **positive** or **negative**.  

It uses **Machine Learning (Logistic Regression)** trained on labeled text data to determine the mood of a review based on the words used.  

The goal is to explore **how text features influence sentiment predictions** — for example, why:

**“👍 Positive words increase the chance of a positive prediction, while 😡 negative words push it toward negative.”**

Try typing or pasting a review in the sidebar to see **how the sentiment prediction changes!**
---
""")

# 🧩 INSERT HERE: Step-by-step usage guide
with st.expander("🪜 Step-by-Step Guide"):
    st.write("""
    1. Enter a text review in the sidebar.  
    2. Click **Predict Sentiment** to see if the review is positive or negative.  
    3. Explore *why* the model predicted that result (based on words used).  
    4. Scroll down to see the dataset and understand what words influence predictions.
    """)

# 🧩 INSERT HERE: Explain the model
with st.expander("📘 How this model works"):
    st.write("""
    This app uses **Logistic Regression**, a simple machine learning algorithm
    that predicts whether a review is **positive (1) or negative (0)** based on the text.

    - **Input features**: Words from the review (converted to numeric features via Bag-of-Words)  
    - **Target**: Sentiment label (0 = negative, 1 = positive)  
    - **Output**: Probability of being positive
    """)

# ------------------------------
# 3️⃣ Sidebar for user inputs
# ------------------------------
st.sidebar.header("Enter Your Review")

# Text input
review_input = st.sidebar.text_area("Type your review here:", "")

# 🧩 INSERT HERE: Example preset for new users
example = st.sidebar.selectbox("Try Example Review", ["None", "Positive Review", "Negative Review"])
if example == "Positive Review":
    review_input = "I absolutely loved this product! It exceeded my expectations."
elif example == "Negative Review":
    review_input = "This was the worst experience ever. I am very disappointed."

# Predict button
if st.sidebar.button("Predict Sentiment") and review_input.strip() != "":
    # Convert input to vector
    input_vect = vectorizer.transform([review_input])
    
    # Make prediction
    prediction = model.predict(input_vect)[0]  # keep as string
    proba = model.predict_proba(input_vect)[0]

    # Show sentiment prediction
    result = "😊 Positive" if prediction.lower() in ["1", "positive"] else "😡 Negative"
    st.subheader(result)

    # Find probability of predicted class
    # Get column index from model.classes_
    pred_idx = list(model.classes_).index(prediction)
    probability = proba[pred_idx]
    st.write(f"Prediction Confidence: {probability*100:.2f}%")

    # Show both probabilities
    positive_idx = list(model.classes_).index("positive") if "positive" in model.classes_ else 1
    negative_idx = list(model.classes_).index("negative") if "negative" in model.classes_ else 0

    st.write(f"🔵 Probability of Positive: {proba[positive_idx]*100:.2f}%")
    st.write(f"⚫ Probability of Negative: {proba[negative_idx]*100:.2f}%")

    # ------------------------------
    # Feature contributions (why positive / negative)
    # ------------------------------
    contributions = input_vect.toarray()[0] * model.coef_[0]
    feature_names = vectorizer.get_feature_names_out()
    contrib_df = pd.DataFrame({
        'Word': feature_names,
        'Contribution': contributions
    }).sort_values(by='Contribution', key=abs, ascending=False)

    ################################################################################################
    with st.expander("🔍 Explain Prediction", expanded=False):
        st.subheader("🤔 Why did the model predict this?")

        # Show top contributing words
        st.write("### 📝 Top words affecting prediction:")
        top_words = contrib_df.head(10)
        for _, row in top_words.iterrows():
            if row['Contribution'] > 0:
                st.write(f"✅ '{row['Word']}' pushed towards Positive")
            else:
                st.write(f"❌ '{row['Word']}' pushed towards Negative")

        # Overall tendency
        overall_score = contributions.sum()
        st.write("### 🧭 Overall Sentiment Tendency:")
        sentiment_prob = 100 / (1 + np.exp(-overall_score))  # sigmoid approximation
        st.progress(sentiment_prob / 100)

        if sentiment_prob >= 50:
            st.success(f"😊 Likely Positive Sentiment ({sentiment_prob:.1f}%)")
        else:
            st.error(f"😡 Likely Negative Sentiment ({sentiment_prob:.1f}%)")

        st.caption("💡 Green ✅ words contributed to positive sentiment, red ❌ words contributed to negative sentiment.")

# ------------------------------
# 4️⃣ Charts
# ------------------------------
st.header("Data Visualization")

# 🧩 Show sample dataset
with st.expander("🧾 View Sample Data"):
    st.dataframe(df.head(10))

    st.markdown("""
    **Feature Descriptions:**
    - **review** → Text of the review  
    - **sentiment** → Sentiment label (0 = Negative, 1 = Positive)
    """)

st.markdown("""
---
### 🎓 Insights from the Sentiment Dataset

This dataset contains text reviews labeled as **positive** or **negative**.

Patterns often observed:
- 😊 Positive reviews usually contain words like *love, excellent, great, amazing*  
- 😡 Negative reviews often contain words like *worst, bad, terrible, disappointed*

The model uses these word patterns to predict sentiment.
---
""")

# 🧩 Feature importance visualization
st.subheader("🧠 Feature Importance (Top Words)")

st.markdown("""
---
### 📘 What Does This Mean?

Each word in the dataset contributes differently to the prediction:

- 📈 **Positive contribution** → pushes the review towards Positive sentiment  
- 📉 **Negative contribution** → pushes the review towards Negative sentiment  

Hover over each bar to see a **plain-language explanation** of the word's effect.
""")

# Get top contributing words from the model
top_features = pd.DataFrame({
    'Word': vectorizer.get_feature_names_out(),
    'Coefficient': model.coef_[0]
}).sort_values(by='Coefficient', key=abs, ascending=False).head(20)

top_features['Effect'] = top_features['Coefficient'].apply(
    lambda c: "Increases Positive Sentiment" if c > 0 else "Increases Negative Sentiment"
)

import altair as alt

chart = (
    alt.Chart(top_features)
    .mark_bar(color='#1f77b4')
    .encode(
        x=alt.X('Word:N', sort=None, title='Word'),
        y=alt.Y('Coefficient:Q', title='Coefficient Value'),
        tooltip=[
            alt.Tooltip('Word:N', title='Word'),
            alt.Tooltip('Coefficient:Q', format=".4f", title='Contribution'),
            alt.Tooltip('Effect:N', title='Interpretation')
        ]
    )
    .properties(width=600, height=400)
)

st.altair_chart(chart, use_container_width=True)
st.caption("💬 Positive values increase likelihood of positive sentiment; negative values increase likelihood of negative sentiment.")

# ------------------------------
# Confusion Matrix
# ------------------------------
st.subheader("🧠 Model Performance (Confusion Matrix)")

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
cm_df = pd.DataFrame(cm, columns=[f'Predicted: {c}' for c in model.classes_],
                     index=[f'Actual: {c}' for c in model.classes_])

cm_long = cm_df.reset_index().melt(id_vars='index')
cm_long.columns = ['Actual', 'Predicted', 'Count']

# Add interpretation
def interpret(row):
    if row['Actual'] == f'Actual: positive' and row['Predicted'] == f'Predicted: positive':
        return "✅ True Positive: Correctly predicted positive"
    elif row['Actual'] == f'Actual: positive' and row['Predicted'] == f'Predicted: negative':
        return "❌ False Negative: Predicted negative but was positive"
    elif row['Actual'] == f'Actual: negative' and row['Predicted'] == f'Predicted: positive':
        return "❌ False Positive: Predicted positive but was negative"
    else:
        return "✅ True Negative: Correctly predicted negative"

cm_long['Interpretation'] = cm_long.apply(interpret, axis=1)

heatmap = alt.Chart(cm_long).mark_rect().encode(
    x=alt.X('Predicted:N', title='Predicted'),
    y=alt.Y('Actual:N', title='Actual'),
    color=alt.Color('Count:Q', scale=alt.Scale(scheme='blues'), title='Count'),
    tooltip=['Actual:N', 'Predicted:N', 'Count:Q', 'Interpretation:N']
).properties(width=400, height=300)

st.altair_chart(heatmap, use_container_width=True)
st.markdown("💬 Hover over each cell to see the number of correctly and incorrectly predicted reviews.")

# ------------------------------
# Beginner-friendly story summary
# ------------------------------
tn, fp, fn, tp = cm.ravel()
total = tn + fp + fn + tp

st.markdown(f"""
### 📢 Model Prediction Summary

Out of **{total} reviews in the test set**:

- 🟢 **{tp + fp} reviews were predicted as Positive**  
- 🔴 **{tn + fn} reviews were predicted as Negative**

Breaking it down:

- 😊 **Total actual Positive reviews:** {tp + fn}  
  → ✅ Model correctly predicted **{tp}** as Positive  
  → ❌ Model missed **{fn}** (predicted Negative)

- 😡 **Total actual Negative reviews:** {tn + fp}  
  → ✅ Model correctly predicted **{tn}** as Negative  
  → ❌ Model wrongly predicted **{fp}** as Positive  

**Overall, the model correctly predicted {(tp+tn)/total*100:.2f}% of reviews.**
""")

# ------------------------------
# 3️⃣ Sentiment Rate by Review Length
# ------------------------------
st.subheader("Sentiment by Review Length")

# Add review length column
df['review_length'] = df['review'].apply(len)

# 1️⃣ Ensure sentiment is numeric
if df['sentiment'].dtype == 'object':
    df['sentiment'] = df['sentiment'].map({'negative': 0, 'positive': 1})

# 2️⃣ Add review length column
df['review_length'] = df['review'].apply(len)

# 3️⃣ Create length bins and labels
length_bins = [0, 50, 100, 150, 200, 250, 300, 500, 1000]
length_labels = [f"{length_bins[i]}-{length_bins[i+1]-1}" for i in range(len(length_bins)-1)]
df['length_group'] = pd.cut(df['review_length'], bins=length_bins, labels=length_labels)

# 4️⃣ Now group by length_group safely
length_summary = df.groupby('length_group')['sentiment'].mean().reset_index()

length_chart = alt.Chart(length_summary).mark_bar().encode(
    x='length_group:N',
    y=alt.Y('sentiment:Q', title='Average Sentiment (0=Negative, 1=Positive)'),
    color='sentiment:Q',
    tooltip=['length_group:N', alt.Tooltip('sentiment:Q', format=".2f", title='Average Sentiment')]
).properties(width=600, height=300)

st.altair_chart(length_chart, use_container_width=True)
st.caption("""
💡 **Insights:**  
- Shorter reviews may tend to be neutral or slightly negative  
- Longer reviews often provide more context and can be more positive  
- Review length alone isn’t the only factor — word choice is key
""")

# ------------------------------
# 4️⃣ Sentiment count
# ------------------------------
st.subheader("Sentiment Distribution")

sentiment_counts = df['sentiment'].map({0:'Negative', 1:'Positive'}).value_counts().reset_index()
sentiment_counts.columns = ['Sentiment', 'Count']

sentiment_chart = alt.Chart(sentiment_counts).mark_bar().encode(
    x='Sentiment:N',
    y='Count:Q',
    color='Sentiment:N',
    tooltip=['Sentiment:N', 'Count:Q']
).properties(width=400, height=300)

st.altair_chart(sentiment_chart, use_container_width=True)
st.caption("""
💡 **Insights:**  
- Visualizes how many reviews are positive vs negative  
- Gives a sense of **class balance** in your dataset
""")

# ------------------------------
# 5️⃣ Top words per sentiment
# ------------------------------
st.subheader("Top Words per Sentiment")

# Get top positive words
pos_indices = np.argsort(model.coef_[0])[::-1][:10]
neg_indices = np.argsort(model.coef_[0])[:10]
feature_names = vectorizer.get_feature_names_out()

top_pos_words = [(feature_names[i], model.coef_[0][i]) for i in pos_indices]
top_neg_words = [(feature_names[i], model.coef_[0][i]) for i in neg_indices]

pos_df = pd.DataFrame(top_pos_words, columns=['Word','Contribution'])
neg_df = pd.DataFrame(top_neg_words, columns=['Word','Contribution'])

# Positive words chart
pos_chart = alt.Chart(pos_df).mark_bar(color='green').encode(
    x='Word:N',
    y='Contribution:Q',
    tooltip=['Word:N','Contribution:Q']
).properties(width=300, height=300)

# Negative words chart
neg_chart = alt.Chart(neg_df).mark_bar(color='red').encode(
    x='Word:N',
    y='Contribution:Q',
    tooltip=['Word:N','Contribution:Q']
).properties(width=300, height=300)

# Display side by side
st.altair_chart(alt.hconcat(pos_chart, neg_chart), use_container_width=True)
st.caption("""
💡 **Insights:**  
- Green bars → words pushing prediction toward **Positive sentiment**  
- Red bars → words pushing prediction toward **Negative sentiment**  
- Hover over bars to see exact contribution values
""")

# ------------------------------
# 7️⃣ FAQ Section
# ------------------------------
st.header("❓ Frequently Asked Questions (FAQ)")

with st.expander("What if my review is very short or very long?"):
    st.write("""
    - The model handles **reviews of different lengths**.  
    - Very short reviews may be harder to classify confidently.  
    - Very long reviews are analyzed based on the words they contain.
    """)

with st.expander("What if my review uses slang or emojis?"):
    st.write("""
    - The model is trained on **text cleaned and preprocessed**.  
    - Common slang or emojis may not always be interpreted correctly.  
    - Consider using **standard text** for better predictions.
    """)

with st.expander("Why does my prediction sometimes differ from my expectation?"):
    st.write("""
    - The model predicts based on **patterns learned from training data**.  
    - It may not always match your subjective opinion — it predicts **statistical sentiment**, not personal preference.
    """)

with st.expander("What does the 'prediction confidence' mean?"):
    st.write("""
    - Confidence shows the model's **estimated probability** that the review is positive or negative.  
    - A **high confidence** means the model is more certain;  
    - A **low confidence** means the model is unsure.
    """)

with st.expander("Can this model predict sentiment for reviews in other languages?"):
    st.write("""
    - No. This model is trained on **English reviews**.  
    - Reviews in other languages may give **unreliable predictions**.
    """)

# ------------------------------
# 8️⃣ Contextual FAQ Section
# ------------------------------
st.header("📜 Sentiment Analysis Context FAQ")

with st.expander("Why might a positive review be predicted as negative?"):
    st.write("""
    - The model looks for **patterns in words**.  
    - Sarcasm, double negatives, or unusual phrasing can cause misclassification.
    """)

with st.expander("Why might a negative review be predicted as positive?"):
    st.write("""
    - Some negative reviews may use **positive words** or context that confuses the model.  
    - Sentiment prediction is based on **statistical likelihood**, not exact meaning.
    """)

with st.expander("Why does short text affect confidence?"):
    st.write("""
    - Short reviews provide **less information** for the model to decide sentiment.  
    - Longer reviews generally allow **more accurate predictions**.
    """)

with st.expander("Does review length guarantee sentiment?"):
    st.write("""
    - No. Short reviews can be positive or negative.  
    - The model considers **word choice**, not just length.
    """)

# ------------------------------
# 9️⃣ Scenario-based & Curiosity-driven FAQ Section
# ------------------------------
st.header("❓ Sentiment Analysis: Scenarios & Curiosity")

with st.expander("If my review is all capital letters, will it affect prediction?"):
    st.write("""
    - Capital letters may indicate **strong emotion**, which can affect confidence.  
    - The model may still classify sentiment correctly based on words.
    """)

with st.expander("If my review contains typos, will it be predicted correctly?"):
    st.write("""
    - Minor typos may be handled by preprocessing, but many spelling errors can reduce accuracy.
    """)

with st.expander("If a review contains both positive and negative words, what happens?"):
    st.write("""
    - The model calculates **overall sentiment probability**.  
    - Mixed reviews may produce **moderate confidence scores**.
    """)

with st.expander("Can I use this model for product reviews, movie reviews, or tweets?"):
    st.write("""
    - The model is trained on **generic text reviews**.  
    - It works best for text similar to the training data; domain-specific reviews may need **retraining or fine-tuning**.
    """)

with st.expander("Can I improve the model's predictions?"):
    st.write("""
    - Yes! You can:
      - Add more **training data**  
      - Clean and **normalize text**  
      - Experiment with **other algorithms** like Decision Tree, Random Forest, or BERT  
      - Deploy improved models on **Streamlit Cloud**  
    """)

# 🧩 INSERT HERE: Learn more / next steps
with st.expander("🚀 Learn More"):
    st.write("""
    - Explore **text preprocessing techniques** (stopword removal, stemming, lemmatization)  
    - Experiment with **TF-IDF or word embeddings** for better features  
    - Try **more advanced models** like LSTM or Transformers  
    - Deploy your next ML/NLP app on **Streamlit Cloud** for free!
    """)
