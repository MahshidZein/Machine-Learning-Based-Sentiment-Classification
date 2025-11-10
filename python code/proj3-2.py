import re
import nltk
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from gensim.models import Word2Vec
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import word_tokenize
import joblib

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

# Preprocessing function for Word2Vec
def preprocess_word2vec(text, remove_stopwords=True, do_lemmatization=True, do_stemming=True):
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

    return words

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

# Word2Vec preprocessing
df['processed_text_word2vec'] = df['comment'].apply(preprocess_word2vec, remove_stopwords=True, do_lemmatization=True, do_stemming=True)

# Train Word2Vec model
word2vec_model = Word2Vec(sentences=df['processed_text_word2vec'], vector_size=100, window=5, min_count=1, workers=4)

# Function to obtain the vector representation of a document for Word2Vec
def document_vector_word2vec(model, doc):
    doc_vector = sum([model.wv[word] for word in doc if word in model.wv])
    return doc_vector / len(doc_vector)

# Create document vectors for each document in the dataset for Word2Vec
df['word2vec_vector'] = df['processed_text_word2vec'].apply(lambda x: document_vector_word2vec(word2vec_model, x))

# Split the data for both Bag of Words and Word2Vec
X_train_bow, X_test_bow, y_train_bow, y_test_bow = train_test_split(X_bow, y_bow, test_size=0.2, random_state=0)
X_train_word2vec, X_test_word2vec, y_train_word2vec, y_test_word2vec = train_test_split(df['word2vec_vector'].to_list(), y_bow, test_size=0.2, random_state=0)

# Train Logistic Regression model for Bag of Words
lr_model_bow = LogisticRegression(max_iter=45000)
lr_model_bow.fit(X_train_bow, y_train_bow)

# Train k-NN model for Bag of Words
knn_model_bow = KNeighborsClassifier()
knn_model_bow.fit(X_train_bow, y_train_bow)

# Train Logistic Regression model for Word2Vec
lr_model_word2vec = LogisticRegression(max_iter=45000)
lr_model_word2vec.fit(X_train_word2vec, y_train_word2vec)

# Train k-NN model for Word2Vec
knn_model_word2vec = KNeighborsClassifier()
knn_model_word2vec.fit(X_train_word2vec, y_train_word2vec)

# Evaluate the models for Bag of Words
lr_predictions_bow = lr_model_bow.predict(X_test_bow)
knn_predictions_bow = knn_model_bow.predict(X_test_bow)

# Evaluate the models for Word2Vec
lr_predictions_word2vec = lr_model_word2vec.predict(X_test_word2vec)
knn_predictions_word2vec = knn_model_word2vec.predict(X_test_word2vec)

# Print results for Bag of Words
print("\nResults for Bag of Words Preprocessing:\n")
print("Logistic Regression:")
analysis(y_test_bow, lr_predictions_bow)

print("\nK-NN:")
analysis(y_test_bow, knn_predictions_bow)

# Print results for Word2Vec
print("\nResults for Word Embedding (Word2Vec) Preprocessing:\n")
print("Logistic Regression:")
analysis(y_test_word2vec, lr_predictions_word2vec)

print("\nK-NN:")
analysis(y_test_word2vec, knn_predictions_word2vec)

# Save the best model for Logistic Regression (Bag of Words)
best_model_lr_bow = None
best_accuracy_lr_bow = 0.0

# Save the best model for k-NN (Bag of Words)
best_model_knn_bow = None
best_accuracy_knn_bow = 0.0

# Save the best model for Logistic Regression (Word2Vec)
best_model_lr_word2vec = None
best_accuracy_lr_word2vec = 0.0

# Save the best model for k-NN (Word2Vec)
best_model_knn_word2vec = None
best_accuracy_knn_word2vec = 0.0

# Compare the results of Logistic Regression and k-NN for Bag of Words
lr_accuracy_bow = accuracy_score(y_test_bow, lr_predictions_bow)
knn_accuracy_bow = accuracy_score(y_test_bow, knn_predictions_bow)

# Compare the results of Logistic Regression and k-NN for Word2Vec
lr_accuracy_word2vec = accuracy_score(y_test_word2vec, lr_predictions_word2vec)
knn_accuracy_word2vec = accuracy_score(y_test_word2vec, knn_predictions_word2vec)

# Identify the best model for Bag of Words (Logistic Regression)
if lr_accuracy_bow > best_accuracy_lr_bow:
    best_model_lr_bow = lr_model_bow
    best_accuracy_lr_bow = lr_accuracy_bow

# Identify the best model for Bag of Words (k-NN)
if knn_accuracy_bow > best_accuracy_knn_bow:
    best_model_knn_bow = knn_model_bow
    best_accuracy_knn_bow = knn_accuracy_bow

# Identify the best model for Word2Vec (Logistic Regression)
if lr_accuracy_word2vec > best_accuracy_lr_word2vec:
    best_model_lr_word2vec = lr_model_word2vec
    best_accuracy_lr_word2vec = lr_accuracy_word2vec

# Identify the best model for Word2Vec (k-NN)
if knn_accuracy_word2vec > best_accuracy_knn_word2vec:
    best_model_knn_word2vec = knn_model_word2vec
    best_accuracy_knn_word2vec = knn_accuracy_word2vec

# Save the best models
joblib.dump(best_model_lr_bow, 'LR_BOW.pkl')
joblib.dump(best_model_knn_bow, 'kNN_BOW.pkl')
joblib.dump(best_model_lr_word2vec, 'LR_Word2Vec.pkl')
joblib.dump(best_model_knn_word2vec, 'kNN_Word2Vec.pkl')

