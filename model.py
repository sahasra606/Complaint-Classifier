# All machine learning steps are in this file.
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report


def clean_data(df):
    # Keep only the two required columns and remove missing values.
    df = df[["complaint", "category"]].dropna().copy()
    df["complaint"] = df["complaint"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df = df[(df["complaint"] != "") & (df["category"] != "")]

    # Remove repeated complaints and identical texts with conflicting labels.
    df["key"] = df["complaint"].str.lower()
    conflicts = df.groupby("key")["category"].transform("nunique") > 1
    df = df[~conflicts].drop_duplicates("key")
    return df.drop(columns="key").reset_index(drop=True)


def train_model(df):
    # 1. Clean the dataset.
    df = clean_data(df)
    counts = df["category"].value_counts()
    if len(counts) < 2 or counts.min() < 5:
        raise ValueError("Use at least two categories, with five unique complaints each.")

    # 2. Separate text (X) and category labels (y).
    X = df["complaint"]
    y = df["category"]

    # 3. Split: 80% for training and 20% for testing.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Stratified K-Fold cross-validation on TRAINING data only.
    k = min(5, int(y_train.value_counts().min()))
    kfold = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

    # Pipeline fits TF-IDF separately inside every fold, avoiding leakage.
    cv_model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=20000),
        MultinomialNB(alpha=0.05, fit_prior=False)
    )
    scores = cross_val_score(cv_model, X_train, y_train, cv=kfold, scoring="accuracy")
    print(f"Stratified {k}-Fold accuracy:", scores.round(4))
    print(f"Average cross-validation accuracy: {scores.mean():.2%}")

    # 5. Convert text to numbers. Learn vocabulary only from training data.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    X_train_vectors = vectorizer.fit_transform(X_train)
    X_test_vectors = vectorizer.transform(X_test)

    # 6. Train Multinomial Naive Bayes (fixed settings from earlier experiments).
    model = MultinomialNB(alpha=0.05, fit_prior=False)
    model.fit(X_train_vectors, y_train)

    # 7. Test the model on unseen complaints.
    predictions = model.predict(X_test_vectors)

    # 8. Evaluate the model. Results appear in the terminal, not the app.
    accuracy = accuracy_score(y_test, predictions)
    print(f"Test accuracy: {accuracy:.2%}")
    print(classification_report(y_test, predictions, zero_division=0))

    return vectorizer, model, accuracy


def predict_complaint(vectorizer, model, complaint):
    # Use the SAME vocabulary learned during training.
    vector = vectorizer.transform([complaint])
    if vector.nnz == 0:
        return "Unknown (no familiar words)"
    return model.predict(vector)[0]
