# ==============================================================================
# PROJECT 1: GLOBAL CHART PREDICTOR (v4.0 — ML UPGRADE)
# Goal: Predict whether a track is a "Chart Breakout" (popularity >= 70)
#       using real audio features and 6-step ML skeleton.
# ==============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. LOAD DATA
# Example Kaggle dataset: "Spotify Tracks Dataset" (dataset.csv)
try:
    df = pd.read_csv('/content/archive.zip')
    # If the real dataset has 'tempo' instead of 'bpm', rename it
    if 'tempo' in df.columns and 'bpm' not in df.columns:
        df = df.rename(columns={'tempo': 'bpm'})
    print(f"Loaded spotify_tracks.csv with {len(df)} tracks!")
except FileNotFoundError:
    print("No local CSV found yet — using a synthetic 200-track sample to test the pipeline.\n")
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame({
        'bpm': rng.integers(75, 160, size=n),
        'danceability': rng.uniform(0.3, 0.95, size=n).round(2),
        'energy': rng.uniform(0.25, 0.98, size=n).round(2),
        'valence': rng.uniform(0.1, 0.95, size=n).round(2),
        'acousticness': rng.uniform(0.01, 0.9, size=n).round(2),
        'popularity': rng.integers(20, 100, size=n)
    })

# 2. CLEAN & CREATE TARGET
# Drop any rows with missing values in key columns
df = df.dropna(subset=['bpm', 'danceability', 'energy', 'valence', 'acousticness', 'popularity']).copy()
df = df.drop_duplicates(subset=['track_name']).copy()

# Create binary target: 1 = Breakout Hit (popularity >= 70), 0 = Standard Track
df['is_breakout'] = (df['popularity'] >= 70).astype(int)

# 3. FEATURE ENGINEERING
energy_dance_score = df['energy'] * df['danceability']
df['energy_dance_score'] = energy_dance_score

features = ['bpm', 'danceability', 'energy', 'valence', 'acousticness', 'energy_dance_score']
X = df[features]
y = df['is_breakout']



# 4. SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



# 5. FIT MODEL
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# 6. EVALUATE & VISUALIZE
preds = model.predict(X_test)
accuracy = accuracy_score(y_test, preds)
print(f"Accuracy = {accuracy * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, preds))



importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=True)
importances.plot(kind='barh', color='#1DB954', title='Audio Feature Importance for Chart Breakout')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.show()
