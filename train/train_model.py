import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

texts = [
    "Win a FREE iPhone now",
    "Limited offer click here",
    "Earn money fast from home",

    "I was charged twice for my subscription",
    "Invoice is wrong for last month",
    "I want a refund",

    "App crashes when I open it",
    "Login page gives error",
    "Password reset does not work",

    "Do you have a student discount?",
    "Where can I find documentation?",
    "How can I change my username?"
]

labels = [
    "spam", "spam", "spam",
    "billing", "billing", "billing",
    "technical", "technical", "technical",
    "general", "general", "general"
]

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression(max_iter=1000))
])

model.fit(texts, labels)
joblib.dump(model, "models/model.joblib")
print("Model saved to joblib file")