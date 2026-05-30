import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score

from preprocess import preprocess_text


# load dataset
data = pd.read_csv("dataset/imdb_reviews.csv")


# clean sentiment labels
data['sentiment'] = data['sentiment'].str.strip().str.lower()


# show labels count
print("\nDataset Labels Count:")
print(data['sentiment'].value_counts())


# preprocess reviews
data['cleaned_review'] = data['review'].apply(preprocess_text)


# features
X = data['cleaned_review']


# labels
y = data['sentiment']


# text to numbers
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(X)


# split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# train model
model = MultinomialNB()

model.fit(X_train, y_train)


# show learned classes
print("\nModel Classes:")
print(model.classes_)


# predictions
predictions = model.predict(X_test)


# accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", accuracy)