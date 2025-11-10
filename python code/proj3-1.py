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

# Preprocessing function
def preprocess(text, do_lemmatization=False, remove_stopwords=False, do_stemming=False):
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

# Analysis function
def analysis(labels, predictions):
    print("Report: Classification\n", classification_report(labels, predictions, target_names=["positive", "negative"]))
    print("Matrix: Confusion\n", confusion_matrix(labels, predictions))
    print("Accuracy:\n", accuracy_score(labels, predictions))

# Load data
df = pd.read_csv('dataset.csv')

# Three scenarios: No preprocessing, basic preprocessing, and advanced preprocessing
for preprocessing_level in [0, 1, 2]:
    if preprocessing_level == 0:
        df['processed_text'] = df['comment']
    elif preprocessing_level == 1:
        df['processed_text'] = df['comment'].apply(preprocess)
    else:
        df['processed_text'] = df['comment'].apply(preprocess, do_lemmatization=True, remove_stopwords=True, do_stemming=True)

    # Convert text to vector using Bag of Words
    vectorizer = CountVectorizer(min_df=5, max_df=0.6)
    X = vectorizer.fit_transform(df['processed_text'])
    y = df['sentiment']  # Positive labels as 1, negative labels as 0

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    # Train Logistic Regression model
    lr_model = LogisticRegression(max_iter=45000)
    lr_model.fit(X_train, y_train)

    # Train k-NN model
    knn_model = KNeighborsClassifier()
    knn_model.fit(X_train, y_train)

    # Evaluate the models
    lr_predictions = lr_model.predict(X_test)
    knn_predictions = knn_model.predict(X_test)

    # Print results
    print(f"\nResults for Preprocessing Level {preprocessing_level}:\n")
    print("Logistic Regression:")
    analysis(y_test, lr_predictions)
    
    print("\nK-NN:")
    analysis(y_test, knn_predictions)
