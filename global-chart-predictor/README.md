[global_chart_predictor_ml_readme.md](https://github.com/user-attachments/files/36721539/global_chart_predictor_ml_readme.md)
# Global Chart Predictor (v4.1 — Audio Features vs. Breakout Hits)

An end-to-end machine learning pipeline analyzing **114,000 Spotify tracks** to test a core music-industry question: *Can a song's raw audio features alone predict whether it becomes a chart breakout hit (`popularity >= 70`)?*

## Pipeline Architecture
1. **Load & Clean:** Ingested `spotify_tracks.csv` (`114,000` rows), dropped missing values, and removed duplicate track entries across genres (`73,608` unique tracks remaining).
2. **Feature Engineering:** Created a composite `energy_dance_score` (`energy * danceability`) alongside `bpm`, `danceability`, `energy`, `valence`, and `acousticness`.
3. **Model:** Trained a `RandomForestClassifier` (`n_estimators=100`, `class_weight='balanced'`, 80/20 train/test split).
4. **Evaluation:** Audited predictions using `classification_report` (Precision, Recall, F1-score) rather than raw accuracy alone.

## Key Finding: Why Raw Accuracy Lies (Data Leakage Audit)
| Stage | Test Rows (`support`) | Accuracy | Precision (Hits) | Recall (Hits) | F1-Score (Hits) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Before Deduplication** (Leakage) | 22,800 | 97.22% | 0.74 | 0.62 | 0.67 |
| **After Deduplication** (Clean) | 14,722 | 97.03% | 0.00 | 0.00 | 0.00 |

### What I Learned
1. **Duplicate Leakage Inflates Metrics:** Removing **40,392 duplicate track entries** eliminated train/test leakage and revealed that the earlier `0.67` F1-score was largely driven by the model memorizing repeated songs across genres.
2. **Class Imbalance Breaks Naive Accuracy:** Because breakout hits represent only **~2.9%** of unique tracks (`425 / 14,722` in the test split), predicting `0` for every song still yields **97.03% accuracy** while catching **zero** hits.
3. **Audio Features Are Not Enough:** Raw sound attributes (`bpm`, `energy`, `danceability`, `valence`, `acousticness`) do not capture the primary drivers of modern breakout hits—such as artist reach, playlisting, label promotion, and short-form video (TikTok) virality.

## Next Steps (Future Upgrades)
- Lower the target threshold or use probability ranking (`predict_proba`) + threshold tuning instead of a default `0.5` cutoff.
- Incorporate **non-audio features** (artist follower count, release momentum, regional streaming velocity) to turn this into a multi-signal predictor.
- Test gradient boosting (`XGBoost` / `LightGBM`) and ROC-AUC / PR-AUC evaluation curves.

## Tech Stack
- **Python** (`pandas`, `numpy`, `matplotlib`, `scikit-learn`)
- **Dataset:** Kaggle Spotify Tracks Dataset (`114,000` tracks)
