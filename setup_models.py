import os
import pickle
import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

# 1. SETUP PATHS
model_dir = "model"
dataset_path = "stage1_labeled_dataset_final.csv"

if not os.path.exists(model_dir):
    os.makedirs(model_dir)

print(">> [SETUP] Starting Local Model Regeneration...")

# 2. CHECK DATASET
if not os.path.exists(dataset_path):
    print(f"CRITICAL ERROR: Could not find '{dataset_path}'.")
    exit(1)

# 3. LOAD DATA & TRAIN
print("   -> Loading Dataset...")
df = pd.read_csv(dataset_path)

print("   -> Training Vectorizer...")
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
X = tfidf.fit_transform(df['processed_message'].astype(str))
y = df['is_bug']

print("   -> Training Classifier (Random Forest)...")
clf = RandomForestClassifier(n_estimators=50, random_state=42)
clf.fit(X, y)

# 4. DEFINE LEXICON (Objective 2)
lexicon = {
    'deadlock': -4.0, 'fatal': -4.0, 'crash': -3.5, 'blocker': -3.5,
    'bug': -2.0, 'error': -2.0, 'fix': 1.5, 'fixed': 1.5, 'clean': 1.5, 
    'success': 3.0, 'resolved': 2.5, 'stable': 2.0
}

# 5. SAVE EVERYTHING TO 'model' FOLDER
print(f"   -> Saving artifacts to '{model_dir}/'...")

with open(os.path.join(model_dir, 'tfidf_vectorizer.pkl'), 'wb') as f:
    pickle.dump(tfidf, f)

with open(os.path.join(model_dir, 'bug_classifier_final.pkl'), 'wb') as f:
    pickle.dump(clf, f)

with open(os.path.join(model_dir, 'tone_lexicon.json'), 'w') as f:
    json.dump(lexicon, f)

print("\n>> SUCCESS: Models are fresh and ready.")
print(">> ACTION: Run 'python commitiq.py' now.")