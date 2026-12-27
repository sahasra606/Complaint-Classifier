# ResolveIQ — beginner edition

A supervised machine learning project that classifies financial complaints using TF-IDF and Multinomial Naive Bayes only.

## Run on Windows

Extract the ZIP and open the folder containing app.py in VS Code. Open Terminal and run:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Only app.py needs to be run. It calls model.py automatically. No paid API or separate model download is needed.

## Five files

- app.py: Streamlit input, predicted category and optional CSV upload.
- model.py: cleaning, splitting, vectorization, training, testing, evaluation and prediction.
- complaints.csv: the included labelled dataset.
- requirements.txt: three Python libraries.
- README.md: setup and explanation.

## What happens in model.py?

1. Pandas drops missing/empty values, repeated complaints, and identical texts with conflicting categories.
2. X contains complaints and y contains their category labels.
3. train_test_split uses 80% for training and 20% for testing. stratify keeps class proportions similar; random_state makes the split reproducible.
4. TF-IDF gives words numerical weights. fit_transform learns vocabulary and IDF from training data only. transform uses that same vocabulary for test and new text.
5. MultinomialNB learns class and word likelihoods from nonnegative TF-IDF features. alpha=0.05 smooths counts; fit_prior=False uses equal prior probabilities. These fixed settings came from earlier training-only tuning. The vectorizer uses individual words and pairs of words, limited to 20,000 features.
6. predict generates categories for the held-out test rows.
7. accuracy_score shows the fraction correctly classified. classification_report prints precision, recall, F1 and support for each category. These metrics appear in the terminal, not the interface.
8. For a new complaint, transform it using the trained vectorizer and predict with the trained model. No familiar words returns Unknown. Other predictions can still be incorrect.

## Dataset provenance

The included CSV is a previously cleaned subset of the public FINCORP dataset:
https://github.com/RohanBh23/FINCORP
Original CSV: https://raw.githubusercontent.com/RohanBh23/FINCORP/main/Database/FINCORP.csv

The original 6,281 records included 3,149 labelled complaints. Earlier preparation selected complaints, mapped original domains to nine categories, masked obvious contact details/long numbers and removed invalid or duplicate entries, producing 2,938 rows. Original SHA256: 42bbe6df0aea911586b0d33b238e07b1d95dae51fb4132a2fbd1853509757b51. Earlier retrieval: 2026-12-27. These are real public examples, not synthetic data. They are not exclusively from Indian banks. Obvious identifiers were masked in the supplied CSV, but this is not guaranteed anonymization.

Categories: transactions/refunds, customer service, loans/interest, credit cards, ATM/debit cards, digital banking, investments/crypto, bank accounts, salary/payroll.

Optional CSV: select a complaint text column and its category column. Use a labelled CSV with a header, comma-separated UTF-8 format, two or more categories and at least five distinct examples for each. Basic cleaning is automatic; labels are used as supplied. A raw FINCORP file containing noncomplaint opinions would need filtering first. Do not upload sensitive account/customer details. The default Streamlit 200 MB limit remains; practical training size depends on RAM. Uploading alone does not train; click Train with this dataset. A new trained model remains active during the session.

## Interview questions

- Why supervised learning? Each training complaint has a known label.
- Why TF-IDF? ML models need numbers; TF-IDF weights informative words.
- Why Naive Bayes? A fast text classifier that works with nonnegative text features.
- Why split before vectorization? To prevent test information leaking into training.
- Why test? To measure how the model performs on unseen examples.
- Why F1 as well as accuracy? Small classes may perform poorly despite high overall accuracy.
- Is it semantic search? No. It predicts one learned category using weighted word features and class probabilities, not embedding similarity.
- Is it an automated resolution system? No. It classifies for potential routing; humans resolve the complaints.
- Limitations: imbalanced categories, vocabulary dependence, no verified India-only coverage, one category per complaint, possible wrong predictions, and no production deployment.

No separate unit-test file is required; all ML evaluation lives in model.py.
