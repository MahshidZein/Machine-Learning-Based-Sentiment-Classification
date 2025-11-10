import re
import nltk
import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


# Preprocessing function for Bag of Words
def preprocess_bow(text, do_lemmatization=False, remove_stopwords=False, do_stemming=False):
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

def analysis(labels, predictions):
    print("Report: Classification\n", classification_report(labels, predictions, target_names=["positive", "negative"]))
    print("Matrix: Confusion\n", confusion_matrix(labels, predictions))
    print("Accuracy:\n", accuracy_score(labels, predictions))

# Load data
df = pd.read_csv('dataset.csv')

# Bag of Words preprocessing
df['processed_text_bow'] = df['comment'].apply(preprocess_bow, do_lemmatization=True, remove_stopwords=True, do_stemming=True)

# Convert text to vector using Bag of Words
vectorizer = CountVectorizer(min_df=5, max_df=0.6)
X_bow = vectorizer.fit_transform(df['processed_text_bow'])
y_bow = df['sentiment']  # Positive labels as 1, negative labels as 0

# Split the data for Bag of Words
X_train_bow, X_test_bow, y_train_bow, y_test_bow = train_test_split(X_bow, y_bow, test_size=0.2, random_state=0)

# Train MLP model
mlp_model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, activation='relu', solver='adam', random_state=1)
mlp_model.fit(X_train_bow, y_train_bow)

# Evaluate the MLP model
mlp_predictions = mlp_model.predict(X_test_bow)

# Print results
print("\nResults for Bag of Words Preprocessing:\n")
print("MLP:")
analysis(y_test_bow, mlp_predictions)

# Save the best model
best_model = mlp_model  # Assuming MLP is the best
joblib.dump(best_model, 'best_model_bow.pkl')
