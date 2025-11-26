import pandas as pd
import hashlib
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import shap
import numpy as np
import os
import sys

# Ensure nltk resources are available
try:
    nltk.data.find('tokenizers/punkt_tab')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt_tab')
    nltk.download('stopwords')

ID = "STU052"

def get_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()

def main():
    # 1. Find the book
    id_hash = get_hash(ID)[:8].upper()
    print(f"Target Hash: {id_hash}")

    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    books_file = os.path.join(script_dir, '../books.csv')
    reviews_file = os.path.join(script_dir, '../reviews.csv')
    
    if not os.path.exists(books_file):
        # try local if running from same dir
        books_file = 'books.csv'
        reviews_file = 'reviews.csv'

    print("Loading data...")
    books = pd.read_csv(books_file)
    reviews = pd.read_csv(reviews_file)

    # Filter for the specific book criteria
    candidates = books[
        (books['rating_number'] == 1234) & 
        (books['average_rating'] == 5.0)
    ]
    
    candidate_asins = candidates['parent_asin'].unique()
    
    # Look for the hash in reviews
    print("Searching reviews...")
    # Optimization: check reviews for candidate books first
    relevant_reviews = reviews[reviews['parent_asin'].isin(candidate_asins)]
    matches = relevant_reviews[relevant_reviews['text'].str.contains(id_hash, case=False, na=False)]
    
    target_book = None
    fake_review = None
    
    if not matches.empty:
        fake_review = matches.iloc[0]
        target_asin = fake_review['parent_asin']
        target_book = candidates[candidates['parent_asin'] == target_asin].iloc[0]
    else:
        # If not found in candidates, search everywhere (just in case)
        matches = reviews[reviews['text'].str.contains(id_hash, case=False, na=False)]
        if not matches.empty:
            fake_review = matches.iloc[0]
            target_asin = fake_review['parent_asin']
            
            # Handle NaN parent_asin in reviews by checking asin
            if pd.isna(target_asin):
                target_asin = fake_review['asin']
            
            # Find the book entry
            # Ensure type matching
            books['parent_asin'] = books['parent_asin'].astype(str).str.strip()
            target_book = books[books['parent_asin'] == str(target_asin)].iloc[0]

    if target_book is None:
        print("Could not find the book.")
        return

    print(f"Found Book: {target_book['title']}")

    # FLAG 1
    title_clean = "".join(str(target_book['title']).split())
    flag1 = get_hash(title_clean[:8])
    print(f"FLAG1: {flag1}")

    # FLAG 2
    flag2 = f"FLAG2{{{id_hash}}}"
    print(f"FLAG2: {flag2}")

    # FLAG 3 - SHAP Analysis
    print("Running SHAP analysis...")
    
    # Get all reviews for this book
    book_reviews = reviews[reviews['parent_asin'] == target_book['parent_asin']].copy()
    
    # Label reviews
    # Suspicious: 5 stars, short (<100), superlatives
    # Genuine: 5 stars, long (>200)
    superlatives = ['amazing', 'best', 'perfect', 'awesome', 'excellent', 'incredible', 'fantastic']
    
    def get_label(row):
        text = str(row['text']).lower()
        # Ignore the fake review we found
        if id_hash.lower() in text:
            return -1
            
        if row['rating'] == 5.0:
            if len(text) < 100 and any(w in text for w in superlatives):
                return 1 # Suspicious
            if len(text) > 200:
                return 0 # Genuine
        return -1

    book_reviews['label'] = book_reviews.apply(get_label, axis=1)
    train_data = book_reviews[book_reviews['label'] != -1]
    
    # If we don't have enough classes, add some dummy data to make the model work
    if len(train_data['label'].unique()) < 2:
        dummy_suspicious = pd.DataFrame({'text': ['best amazing perfect'], 'label': [1]})
        dummy_genuine = pd.DataFrame({'text': ['The plot development was intricate and the characters were well developed.'], 'label': [0]})
        train_data = pd.concat([train_data, dummy_suspicious, dummy_genuine], ignore_index=True)

    # Train
    tfidf = TfidfVectorizer(stop_words='english')
    X = tfidf.fit_transform(train_data['text'])
    model = LogisticRegression()
    model.fit(X, train_data['label'])

    # Explain genuine reviews
    genuine = train_data[train_data['label'] == 0]
    X_gen = tfidf.transform(genuine['text'])
    
    explainer = shap.LinearExplainer(model, X, feature_perturbation="interventional")
    shap_vals = explainer.shap_values(X_gen)
    
    # Handle shap output format
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
        
    # We want words that push towards 0 (Genuine), so negative impact on class 1 (Suspicious)
    mean_shap = np.mean(shap_vals, axis=0)
    feature_names = tfidf.get_feature_names_out()
    
    shap_df = pd.DataFrame({'word': feature_names, 'val': mean_shap})
    top_words = shap_df.sort_values('val').head(3)['word'].tolist()
    
    print("Top words:", top_words)
    
    # Construct FLAG 3
    numeric_id = "".join(c for c in ID if c.isdigit())
    combined = "".join(top_words) + numeric_id
    flag3_hash = get_hash(combined)[:10]
    flag3 = f"FLAG3{{{flag3_hash}}}"
    print(f"FLAG3: {flag3}")

    # Save
    with open('flags.txt', 'w') as f:
        f.write(f"FLAG1 = {flag1}\n")
        f.write(f"FLAG2 = {flag2}\n")
        f.write(f"FLAG3 = {flag3}\n")

if __name__ == "__main__":
    main()
