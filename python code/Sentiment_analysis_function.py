import re
import nltk
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import word_tokenize

# Additional preprocessing function for advanced level
def advanced_preprocess(text, do_lemmatization=False, remove_stopwords=False, do_stemming=False):
    text = text.lower()  # Convert to lowercase
    text = ''.join([i for i in text if not i.isdigit()])
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    words = word_tokenize(text)  # Tokenization

    if remove_stopwords:
        stop_words = set(stopwords.words('english'))
        words = [word for word in words if word not in stop_words]

    if do_lemmatization:
        lemmatizer = WordNetLemmatizer()
        words = [lemmatizer.lemmatize(word) for word in words]

    if do_stemming:
        stemmer = PorterStemmer()
        words = [stemmer.stem(word) for word in words]

    return " ".join(words)

# Sentiment analysis function
def sentiment_analysis(text):
    # Perform sentiment analysis (example: using a pre-trained model or library)
    # You can replace the following line with your sentiment analysis implementation
    return "positive" if "good" in text else "negative"

# Analysis function
def analysis(labels, predictions):
    print("Report: Classification\n", classification_report(labels, predictions, target_names=["positive", "negative"]))
    print("Matrix: Confusion\n", confusion_matrix(labels, predictions))
    print("Accuracy:\n", accuracy_score(labels, predictions))

# Load data
df = pd.read_csv('dataset.csv')

# Additional preprocessing for advanced level
df['advanced_processed_text'] = df['comment'].apply(advanced_preprocess, do_lemmatization=True, remove_stopwords=True, do_stemming=True)

# Sentiment analysis for advanced level
df['sentiment_prediction'] = df['advanced_processed_text'].apply(sentiment_analysis)

# Combine sentiment predictions with the original text
df['sentiment_text'] = df['sentiment_prediction'] + ' ' + df['comment']

# Convert text to vector using Bag of Words
vectorizer = CountVectorizer(min_df=5, max_df=0.6)
X_advanced = vectorizer.fit_transform(df['sentiment_text'])
y_advanced = df['sentiment']  # Positive labels as 1, negative labels as 0

# Split the data
X_train_advanced, X_test_advanced, y_train_advanced, y_test_advanced = train_test_split(X_advanced, y_advanced, test_size=0.2, random_state=0)

# Train Logistic Regression model for advanced level
lr_model_advanced = LogisticRegression(max_iter=45000)
lr_model_advanced.fit(X_train_advanced, y_train_advanced)

# Train k-NN model for advanced level
knn_model_advanced = KNeighborsClassifier()
knn_model_advanced.fit(X_train_advanced, y_train_advanced)

# Evaluate the models for advanced level
lr_predictions_advanced = lr_model_advanced.predict(X_test_advanced)
knn_predictions_advanced = knn_model_advanced.predict(X_test_advanced)

# Print results for advanced level
print("\nResults for Advanced Preprocessing with Additional Steps:\n")
print("Logistic Regression:")
analysis(y_test_advanced, lr_predictions_advanced)

print("\nK-NN:")
analysis(y_test_advanced, knn_predictions_advanced)
