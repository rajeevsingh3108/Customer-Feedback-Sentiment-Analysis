import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Download necessary resources
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("wordnet")

# Load dataset
df = pd.read_excel("Customer_Feedback_500.xlsx")

print(df.head())

# Text Preprocessing Function
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = str(text).lower()
    text = "".join([char for char in text if char not in string.punctuation])
    tokens = nltk.word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

df["clean_text"] = df["Feedback_Text"].apply(preprocess)

# Feature Engineering (TF-IDF)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["clean_text"])
y = df["Sentiment"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

# Model (Naive Bayes)
model = MultinomialNB()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

# Plot Confusion Matrix
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Sentiment Count Plot
plt.figure(figsize=(6,4))
sns.countplot(x=df["Sentiment"])
plt.title("Sentiment Count")
plt.show()

# WordClouds
positive_text = " ".join(df[df["Sentiment"]=="Positive"]["clean_text"])
negative_text = " ".join(df[df["Sentiment"]=="Negative"]["clean_text"])

# Positive wordcloud
wc_pos = WordCloud(width=800, height=400, background_color="white").generate(positive_text)
plt.imshow(wc_pos)
plt.axis("off")
plt.title("Positive Word Cloud")
plt.show()

# Negative wordcloud
wc_neg = WordCloud(width=800, height=400, background_color="white").generate(negative_text)
plt.imshow(wc_neg)
plt.axis("off")
plt.title("Negative Word Cloud")
plt.show()

# Demo Prediction
sample = "Product was damaged, very poor experience."
processed = preprocess(sample)
vectorized = vectorizer.transform([processed])
print("\nSample Prediction:", model.predict(vectorized)[0])
