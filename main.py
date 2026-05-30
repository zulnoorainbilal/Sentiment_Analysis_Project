from model import model, vectorizer
from preprocess import preprocess_text


while True:

    review = input("Enter Review: ")

    cleaned = preprocess_text(review)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)

    print("Predicted Sentiment:", prediction[0])

    again = input("Check another review? (y/n): ")

    if again.lower() != 'y':
        break
    