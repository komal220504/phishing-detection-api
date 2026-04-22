from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

data = [
    ("paypal login verify account", 1),
    ("secure bank update password", 1),
    ("google homepage search", 0),
    ("amazon shopping cart", 0),
]

texts, labels = zip(*data)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

model = LogisticRegression()
model.fit(X, labels)

joblib.dump((model, vectorizer), "models/url_model.pkl")