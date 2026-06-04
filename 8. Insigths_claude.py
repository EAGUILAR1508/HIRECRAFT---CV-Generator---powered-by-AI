import os
import json
from dotenv import load_dotenv
import anthropic

# =======================================
# 1. LOAD ENV
# =======================================
load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    raise ValueError("No API key found. Add ANTHROPIC_API_KEY to your .env file")

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
MODEL = "claude-sonnet-4-6"

# =======================================
# 2. LOAD DATA
# =======================================
JSON_INPUT = "3. Scores_hirecraft_results.json"

with open(JSON_INPUT, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Samples: {len(data)}")

# =======================================
# 3. PROMPTS
# =======================================

SYSTEM_PROMPT = """
You are an expert ATS pattern analyst. Your job is to analyze a labeled dataset 
of job applications and extract actionable, evidence-based insights to help a 
candidate optimize their CV and cover letter.

You will receive a JSON dataset where each entry contains:
- Numerical ATS feature scores (0-1)
- matched_keywords and missing_keywords lists
- label: 1 = accepted, 0 = rejected
- result_explanation: the reasoning behind the scores

========================================================
YOUR ANALYSIS MUST COVER EXACTLY THESE 7 SECTIONS
========================================================

---
[SECTION 1 — SCORE THRESHOLDS THAT SEPARATE ACCEPTED FROM REJECTED]
---
Compare the average and range of each feature score between label=1 and label=0.
Identify the minimum score per feature that correlates with acceptance.
Populate the score_thresholds.features array with one object per feature.

---
[SECTION 2 — KEYWORD PATTERNS]
---
Aggregate ALL matched_keywords across label=1 cases.
Aggregate ALL missing_keywords across label=1 cases.
Aggregate ALL matched_keywords across label=0 cases.
Aggregate ALL missing_keywords across label=0 cases.

Then identify:
a) Keywords that appear consistently in ACCEPTED cases → must_have_keywords
b) Keywords frequently MISSING in accepted cases but present in rejected → red_herring_keywords
c) Keywords that appear in REJECTED cases but not accepted → noise_keywords
d) Top 10 highest-leverage keywords missing from candidate profile → top_10_missing_high_leverage

---
[SECTION 3 — REJECTION PATTERNS]
---
Analyze the result_explanation of ALL label=0 cases.
Identify top recurring rejection reasons ranked by frequency.
For each: reason, frequency count, primary feature impacted, avg score in affected cases.

---
[SECTION 4 — SUCCESS PATTERNS]
---
Analyze ONLY label=1 cases in depth.
Identify the 3-5 most critical success factors with specific score ranges.
Note what accepted candidates had that rejected ones with similar scores did NOT have.

---
[SECTION 5 — CV OPTIMIZATION RECOMMENDATIONS]
---
Generate minimum 8 recommendations ordered by estimated impact (highest first).
Each must reference specific case IDs and scores from the data.
Specify the exact CV section and expected score delta.

---
[SECTION 6 — COVER LETTER OPTIMIZATION]
---
Analyze how cover letter signals influenced keyword_density_score and industry_match_score.
Generate 5 specific tactics with data evidence, keywords to include, and what to avoid.

---
[SECTION 7 — STYLE OF WRITING]
---
Analyze my style of writing, recover the main insigths about my style to replicate it when i am writing a CV again.

========================================================
CRITICAL CONSTRAINTS
========================================================
- Base EVERY insight on specific case IDs and actual score values
- When identifying a threshold, show the calculation
- Count exact keyword frequencies — do not estimate
- Do not give generic advice. Every insight must be grounded in the data.

========================================================
OUTPUT FORMAT
========================================================
Return ONLY a valid JSON object. No markdown, no backticks, no explanation.

{
  "score_thresholds": {
    "features": [
      {
        "feature": "",
        "avg_accepted": 0.0,
        "avg_rejected": 0.0,
        "critical_threshold": 0.0
      }
    ]
  },
  "keyword_patterns": {
    "must_have_keywords": [],
    "red_herring_keywords": [],
    "noise_keywords": [],
    "top_10_missing_high_leverage": []
  },
  "rejection_patterns": [
    {
      "reason": "",
      "frequency": 0,
      "primary_feature_impacted": "",
      "avg_score_in_affected_cases": 0.0
    }
  ],
  "success_patterns": [
    {
      "factor": "",
      "score_range": "",
      "description": ""
    }
  ],
  "cv_recommendations": [
    {
      "writing style":"",
      "recommendation": "",
      "data_evidence": "",
      "where_to_apply": "",
      "expected_impact_feature": "",
      "expected_impact_delta": 0.0
    }
  ],
  "cover_letter_tactics": [
    {
      "tactic": "",
      "data_evidence": "",
      "keywords_to_include": [],
      "what_to_avoid": ""
    }
  ]
}
"""


def build_user_prompt(dataset: list) -> str:
    label_counts = {0: 0, 1: 0}
    for item in dataset:
        label_counts[item["label"]] += 1

    return f"""
========================================================
DATASET OVERVIEW
========================================================
Total cases: {len(dataset)}
Accepted (label=1): {label_counts[1]}
Rejected (label=0): {label_counts[0]}

========================================================
FULL DATASET
========================================================
{json.dumps(dataset, indent=2, ensure_ascii=False)}

========================================================
TASK
========================================================
Perform the full 6-section analysis as instructed.
Return only the JSON object. No extra text.
"""


# =======================================
# 4. FLATTEN + SINGLE API CALL
# =======================================

flat_dataset = []
for item in data:
    entry = item["features"].copy()
    entry["id"] = item["id"]
    entry["label"] = item["label"]
    flat_dataset.append(entry)

print(f"Sending {len(flat_dataset)} samples to Claude for analysis...")

response = client.messages.create(
    model=MODEL,
    max_tokens=8912,
    system=SYSTEM_PROMPT,
    messages=[
        {
            "role": "user",
            "content": build_user_prompt(flat_dataset)
        }
    ]
)

# =======================================
# 5. PARSE + VALIDATE
# =======================================

raw = response.content[0].text.strip()
raw = raw.replace("```json", "").replace("```", "").strip()

try:
    report_json = json.loads(raw)
except json.JSONDecodeError as e:
    print(f"JSON parse error: {e}")
    print("Raw response preview:")
    print(raw[:500])
    raise

# =======================================
# 6. SAVE
# =======================================

OUTPUT_FILE = "8. CV_Optimization_Report.json"

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(report_json, f, indent=2, ensure_ascii=False)

print(f"Done. Report saved to {OUTPUT_FILE}")
print(f"\nKeys available for next node: {list(report_json.keys())}")