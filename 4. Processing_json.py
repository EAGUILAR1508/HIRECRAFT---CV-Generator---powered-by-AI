import pandas as pd
import json

# ====================================
# 1. LOAD JSON
# ====================================
FILE_PATH = "3. Scores_hirecraft_results.json"

with open(FILE_PATH, "r", encoding="utf-8") as f:
    results = json.load(f)

print("Total registros:", len(results))


# ====================================
# 2. CLEAN FUNCTION
# ====================================
def clean_json_string(raw_text):
    return raw_text.replace("```json", "").replace("```", "").strip()


# ====================================
# 3. NORMALIZATION
# ====================================
rows = []

for item in results:

    feature_block = item.get("features", {})

    # 🔴 Caso: JSON sucio
    if "error" in feature_block:
        raw_text = feature_block.get("raw", "")
        cleaned = clean_json_string(raw_text)

        try:
            features = json.loads(cleaned)
        except:
            print("Skipping row due to parse error")
            continue

    # 🟢 Caso: JSON limpio
    else:
        features = feature_block

    row = {
        "overall_experience_match": features.get("overall_experience_match", 0),
        "german_score": features.get("german_score", 0),
        "english_score": features.get("english_score", 0),
        "keyword_density_score": features.get("keyword_density_score", 0),
        "industry_match_score": features.get("industry_match_score", 0),
        "skills_score": features.get("skills_score", 0),
        "matched_keywords_ratio": features.get("matched_keywords_ratio", 0),
        "missing_keywords_ratio": features.get("missing_keywords_ratio", 0),

        # features derivadas
        "num_matched_keywords": len(features.get("matched_keywords", [])),
        "num_missing_keywords": len(features.get("missing_keywords", [])),

        "label": item.get("label", 0)
    }

    rows.append(row)


# ====================================
# 4. DATAFRAME
# ====================================
df = pd.DataFrame(rows)

print(df.head())
print("Shape:", df.shape)


# ====================================
# 5. SAVE
# ====================================
df.to_csv("5. Hirecraft_features.csv", index=False)
df.to_json("5. Hirecraft_features.json", orient="records", indent=2)