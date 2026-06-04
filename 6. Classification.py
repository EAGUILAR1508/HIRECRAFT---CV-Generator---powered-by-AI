import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, recall_score
from sklearn.ensemble import RandomForestClassifier

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv("5. Hirecraft_features.csv")

# =========================
# 2. NORMALIZATION
# =========================

df["matched_words_normalized"] = (
    (df["num_matched_keywords"] - df["num_matched_keywords"].min()) /
    (df["num_matched_keywords"].max() - df["num_matched_keywords"].min() + 1e-8)
).round(2)

df["missing_words_normalized"] = (
    (df["num_missing_keywords"] - df["num_missing_keywords"].min()) /
    (df["num_missing_keywords"].max() - df["num_missing_keywords"].min() + 1e-8)
).round(2)

# Drop originales
df = df.drop(["num_matched_keywords", "num_missing_keywords"], axis=1)

# =========================
# 3. LABEL AL FINAL
# =========================
df = df[[c for c in df.columns if c != "label"] + ["label"]]

# Save dataset limpio
df.to_csv("6. Classification.csv", index=False)

print(df.describe())
print("Shape:", df.shape)

cols = [
    "overall_experience_match",
    "keyword_density_score",
    "industry_match_score",
    "skills_score",
    "label"
]

df = df[cols]

# =========================
# 4. SPLIT
# =========================
X = df.drop("label", axis=1)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 5. MODEL (TRAIN)
# =========================
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)  

# =========================
# 6. CROSS VALIDATION
# =========================
cv_scores = cross_val_score(model, X, y, cv=5)

print("CV Scores:", cv_scores)
print("Mean CV accuracy:", cv_scores.mean())

# =========================
# 7. TEST EVALUATION
# =========================
y_pred = model.predict(X_test)

print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("Recall clase 1:", recall_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# =========================
# 8. FEATURE IMPORTANCE (CLAVE)
# =========================
feat_imp = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nFeature Importance:")
print(feat_imp)