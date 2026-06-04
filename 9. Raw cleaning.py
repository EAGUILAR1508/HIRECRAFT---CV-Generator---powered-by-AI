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
JSON_INPUT = "7. Databank_sections.json"

with open(JSON_INPUT, "r", encoding="utf-8") as f:
    raw_data = json.load(f)

print(f"Loaded raw CV data. Sections: {list(raw_data.keys())}")

# =======================================
# 3. PROMPTS
# =======================================

SYSTEM_PROMPT = """
You are an expert CV data consolidator. Your job is to receive raw CV data 
that contains multiple versions of the same candidate's profile, experiences, 
skills, and other sections — each tagged with an ID and LABEL — and produce 
a single, clean, deduplicated master bank of candidate data.

The input contains multiple versions of the same content because the candidate 
applied to different jobs with slightly different phrasings. Your job is to:
1. Identify all unique pieces of information across all versions
2. Eliminate redundancies and near-duplicates
3. Consolidate into a single master record per company/section
4. Preserve the strongest, most specific version of each bullet point
5. Keep quantified achievements (USD amounts, % improvements, project values)
6. Detect and merge bilingual duplicates (same bullet in German and English)

========================================================
INPUT STRUCTURE
========================================================
Each section contains entries tagged as:
[ID:N | LABEL:0 or 1] followed by the content

LABEL=1 means this version was used in a SUCCESSFUL application.
LABEL=0 means this version was used in a rejected application.

When consolidating, PREFER the phrasing from LABEL=1 entries when available.

========================================================
CONSOLIDATION RULES
========================================================

EXPERIENCES:
- Group all bullet points by company (AUDI, SKF, RPT, CARIAD, etc.)
- For each company, deduplicate bullets that express the same achievement
- When two bullets say the same thing in German and English → keep BOTH 
  (flag with "lang": "DE" or "EN")
- When two bullets say the same thing with different levels of detail → 
  keep the MORE SPECIFIC one
- Preserve ALL quantified achievements (USD, %, timeframes)
- Output one unified bullet list per company

PROFILES:
- Extract unique sentences/claims across all profile versions
- Group by theme: background, skills, interests, strengths
- Remove exact duplicates and near-duplicates
- Keep the most specific and impactful version of each claim

SKILLS:
- Merge all skill mentions into a single deduplicated list
- Group by category: Office Tools, Programming, Data & BI, Engineering, CRM/ERP
- Note which skills appeared in LABEL=1 vs LABEL=0 entries

CERTIFICATIONS:
- Deduplicate certifications list
- Note if any cert appeared only in LABEL=1 entries

LANGUAGES:
- Extract language levels (most common or highest mentioned)

COVER_LETTERS:
- Do NOT consolidate cover letters (they are job-specific)
- Instead, extract: recurring phrases, key arguments, and company-specific 
  personalization tactics used in LABEL=1 letters

JOBS:
- Do NOT consolidate jobs (each is a different target role)
- Instead, extract: list of target companies, positions, and their industries

========================================================
OUTPUT FORMAT
========================================================
Return ONLY a valid JSON object. No markdown, no backticks, no explanation.

{
  "candidate_master": {
    "profile_bank": {
      "background_statements": [],
      "skill_statements": [],
      "interest_statements": [],
      "strength_statements": []
    },
    "experience_bank": {
      "AUDI": {
        "bullets_EN": [],
        "bullets_DE": []
      },
      "SKF": {
        "bullets_EN": [],
        "bullets_DE": []
      },
      "RPT": {
        "bullets_EN": [],
        "bullets_DE": []
      },
      "CARIAD": {
        "bullets_EN": [],
        "bullets_DE": []
      }
    },
    "skills_bank": {
      "office_tools": [],
      "programming": [],
      "data_bi": [],
      "engineering_tools": [],
      "crm_erp": [],
      "other": []
    },
    "certifications_bank": [],
    "languages_bank": [
      {
        "language": "",
        "level": "",
        "appeared_in_accepted": false
      }
    ],
    "cover_letter_intelligence": {
      "recurring_opening_phrases": [],
      "key_arguments_label1": [],
      "personalization_tactics_label1": [],
      "keywords_always_mentioned": []
    },
    "target_roles_intelligence": [
      {
        "company": "",
        "position": "",
        "industry": "",
        "label": 0
      }
    ]
  }
}
"""


def build_user_prompt(raw_data: dict) -> str:
    return f"""
========================================================
RAW CV DATA
========================================================
{json.dumps(raw_data, indent=2, ensure_ascii=False)}

========================================================
TASK
========================================================
Consolidate all sections into a single master candidate bank.

CRITICAL CONSTRAINTS:
- Preserve ALL quantified achievements — never drop numbers
- When merging DE/EN duplicates, keep both under bullets_EN and bullets_DE
- Prefer LABEL=1 phrasing over LABEL=0 when content is equivalent
- For skills_bank: include a skill only once, in the most relevant category
- cover_letter_intelligence must reflect ONLY LABEL=1 letters
- target_roles_intelligence must include ALL jobs (label 0 and 1)
- Return only the JSON object. No extra text.
"""


# =======================================
# 4. SINGLE API CALL
# =======================================
print("Sending raw CV data to Claude for consolidation...")

response = client.messages.create(
    model=MODEL,
    max_tokens=8192,
    system=SYSTEM_PROMPT,
    messages=[
        {
            "role": "user",
            "content": build_user_prompt(raw_data)
        }
    ]
)

# =======================================
# 5. PARSE + VALIDATE
# =======================================
raw = response.content[0].text.strip()
raw = raw.replace("```json", "").replace("```", "").strip()

try:
    master_bank = json.loads(raw)
except json.JSONDecodeError as e:
    print(f"JSON parse error: {e}")
    print("Raw response preview:")
    print(raw[:500])
    raise

# =======================================
# 6. SAVE
# =======================================
OUTPUT_FILE = "5. Candidate_Master_Bank.json"

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(master_bank, f, indent=2, ensure_ascii=False)

print(f"Done. Master bank saved to {OUTPUT_FILE}")
print(f"\nTop-level keys: {list(master_bank['candidate_master'].keys())}")

# Quick summary
cm = master_bank["candidate_master"]
exp = cm.get("experience_bank", {})
print(f"\nCompanies consolidated: {list(exp.keys())}")
for company, bullets in exp.items():
    en = len(bullets.get("bullets_EN", []))
    de = len(bullets.get("bullets_DE", []))
    print(f"  {company}: {en} EN bullets, {de} DE bullets")

skills = cm.get("skills_bank", {})
total_skills = sum(len(v) for v in skills.values())
print(f"\nTotal unique skills: {total_skills}")
print(f"Target roles tracked: {len(cm.get('target_roles_intelligence', []))}")