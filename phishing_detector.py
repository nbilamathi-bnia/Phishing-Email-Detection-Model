import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Load Dataset
data = pd.read_csv("emails.csv")

# Features and Labels
X = data["text"]
y = data["label"]

# Convert text into numerical values
vectorizer = TfidfVectorizer(
    stop_words="english",
    lowercase=True
)

X = vectorizer.fit_transform(X)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Train Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("=" * 50)
print("PHISHING EMAIL DETECTION MODEL")
print("=" * 50)
print(f"Accuracy: {accuracy * 100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

display.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

# User Testing
while True:

    email = input(
        "\nEnter an email message (type exit to quit):\n"
    )

    if email.lower() == "exit":
        break

    email_data = vectorizer.transform([email])

    prediction = model.predict(email_data)

    probability = model.predict_proba(email_data)

    confidence = (
        max(probability[0]) * 100
    )

    print("\nPrediction:")

    if prediction[0] == "phishing":
        print("⚠️ PHISHING EMAIL")
    else:
        print("✅ SAFE EMAIL")

    print(
        f"Confidence: {confidence:.2f}%"
    )