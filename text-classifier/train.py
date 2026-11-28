import joblib
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

CATEGORIES = ["sci.space", "rec.sport.hockey", "comp.graphics", "talk.politics.misc"]
REMOVE = ("headers", "footers", "quotes")

train = fetch_20newsgroups(subset="train", categories=CATEGORIES, remove=REMOVE)
test = fetch_20newsgroups(subset="test", categories=CATEGORIES, remove=REMOVE)

model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=20000)),
    ("clf", LogisticRegression(max_iter=1000)),
])
model.fit(train.data, train.target)

pred = model.predict(test.data)
print(classification_report(test.target, pred, target_names=train.target_names))

joblib.dump({"model": model, "labels": train.target_names}, "models/classifier.joblib")
print("Saved models/classifier.joblib")
