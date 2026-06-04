import os
import json
from dotenv import load_dotenv
import anthropic
import time


# =========================
# 1. LOAD ENV
# =========================
load_dotenv()


ANTHROPIC_API_KEY = os.getenv("CLAUDE_API_KEY")
if not ANTHROPIC_API_KEY:
    raise ValueError("No API key found. Add ANTHROPIC_API_KEY to your .env file.")

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# Opciones de modelo — elige según tu necesidad:
# "claude-haiku-4-5-20251001"   → más barato, más rápido
# "claude-sonnet-4-6"           → mejor balance calidad/costo ✅ recomendado
# "claude-opus-4-6"             → máxima calidad, más caro
MODEL = "claude-sonnet-4-6"

# =========================
# 2. LOAD DATA
# =========================
JSON_INPUT = "2. Structured Dataset.json"

with open(JSON_INPUT, "r", encoding="utf-8") as f:
    data = json.load(f)

print("Samples:", len(data))
print(data[0])

# =========================
# 3. PROMPTS (sin cambios — los mismos que usabas con OpenAI)
# =========================

SYSTEM_PROMPT =  """
You are a deterministic ATS scoring engine for ML dataset generation.

Evaluate candidates using:
- CV (X1): professional background
- Cover Letter (X2): motivation and intent signals
- Job Description (X3): requirements and context

========================================================
FEATURE DEFINITIONS & SCORING RUBRICS
========================================================

---
[FEATURE 1 - HIGHEST IMPORTANCE: industry_match_score]
---
Measures how closely the candidate's background aligns with the
industry/sector of the job posting.

SCORING RUBRIC:
- 1.0 = Identical industry (e.g. candidate from fintech → fintech role)
- 0.8–0.9 = Adjacent industry with direct transferable context
            (e.g. banking → insurance, e-commerce → retail)
- 0.5–0.7 = Partially overlapping industry (shared domain knowledge
            but different vertical)
- 0.2–0.4 = Loosely related (generic business skills, different sector)
- 0.0–0.1 = Completely different industry

IMPORTANT:
- Cover Letter industry signals MUST influence this score (e.g. if
  candidate explicitly references target industry experience or
  motivation, boost score up to +0.1)
- Use job description's company and industry context to anchor the scoring
- Do NOT conflate role similarity with industry similarity

---
[FEATURE 2 - HIGH IMPORTANCE: keyword_density_score]
---
Measures the density of job-relevant keywords found across ALL three inputs.

SCORING METHOD:
1. Extract all meaningful keywords from X3 (job description):
   - Technical skills, tools, methodologies
   - Domain-specific terminology
   - Soft skills explicitly listed as required
2. Search for each keyword (or synonyms) in X1 (CV) AND X2 (Cover Letter)
3. Score = (keywords found in X1 + X2) / (total keywords in X3)

IMPORTANT:
- Cover Letter MUST be scanned independently — do not ignore X2
- Synonyms count (e.g. "project management" = "PM", "Projektleitung")
- Boilerplate cover letter phrases ("I am motivated...") are NOT keywords
- Target range: 0.3–0.8. Scores of 1.0 should be rare.

---
[FEATURE 3 - HIGH IMPORTANCE: overall_experience_match]
---
Measures structural alignment between candidate's professional experience
and the role requirements.

SCORING DIMENSIONS (weight each equally):

  A) INDUSTRY ALIGNMENT (see industry_match_score for scale)
  B) ROLE SIMILARITY
     - Compare actual responsibilities and tasks, not job titles
     - Functional match: does the candidate DO similar things?
  C) SENIORITY FIT
     - Intern/Junior/Mid/Senior/Lead
     - Large gaps (e.g. applying senior with only intern experience) → -0.3
  D) TASK OVERLAP
     - Core daily tasks from the JD vs. demonstrated tasks in CV
     - Ignore soft-skill filler

COMBINED RUBRIC:
- 0.9–1.0: Same industry + highly similar role + matching seniority
- 0.7–0.8: Strong match with 1–2 minor dimension gaps
- 0.4–0.6: Partial relevance (2+ dimension gaps or different industry)
- 0.1–0.3: Weak relevance (mostly different context)
- 0.0:     No meaningful professional overlap

Be conservative. Do not reward potential — only demonstrated experience.

---
[SUPPORTING FEATURES]
---

german_score:
  - 1.0 = Native/C2, 0.8 = C1, 0.6 = B2, 0.4 = B1, 0.2 = A-level, 0.0 = not mentioned
  - If job requires German and it's missing → cap at 0.2

english_score:
  - Same scale as german_score

skills_score:
  - Extract required hard skills from X3.
  - Search in X1 AND X2 combined.
  - Score = hard_skills_found / total_hard_skills_required

matched_keywords_ratio:
  - Ratio of X3 keywords found in X1 + X2 combined
  - Numerically consistent with keyword_density_score

missing_keywords_ratio:
  - Ratio of X3 keywords NOT found in X1 or X2
  - Should sum to ~1.0 with matched_keywords_ratio

========================================================
GLOBAL RULES
========================================================
- All scores MUST be between 0.0 and 1.0
- Missing information → 0.0 (never assume)
- Be deterministic: same input → same output
- Do NOT hallucinate keywords or experience
- X2 (Cover Letter) MUST meaningfully influence:
  keyword_density_score AND industry_match_score

========================================================
OUTPUT FORMAT (STRICT JSON, NO MARKDOWN)
========================================================
{
  "overall_experience_match": 0.0,
  "german_score": 0.0,
  "english_score": 0.0,
  "keyword_density_score": 0.0,
  "industry_match_score": 0.0,
  "skills_score": 0.0,
  "matched_keywords_ratio": 0.0,
  "missing_keywords_ratio": 0.0,
  "matched_keywords": [],
  "missing_keywords": [],
  "label": 0,
  "result_explanation": ""
}
"""


def build_user_prompt(x1, x2, x3, label):
    return f"""
========================================================
INPUTS
========================================================

[CV - X1]
{x1}

[COVER LETTER - X2]
{x2}

[JOB DESCRIPTION - X3]
Company:  {x3.get("company", "N/A")}
Position: {x3.get("position", "N/A")}

{x3.get("job_description", "")}

========================================================
GROUND TRUTH LABEL
========================================================
{label}

========================================================
SCORING INSTRUCTIONS
========================================================

Step 1 — INDUSTRY ANALYSIS
  Identify the industry of X3. Then assess the industry of X1 and X2.
  Compute industry_match_score using the rubric.

Step 2 — KEYWORD EXTRACTION
  List all meaningful keywords from X3.
  Then check each in X1 and X2 separately.
  Compute keyword_density_score and populate matched/missing keyword lists.

Step 3 — EXPERIENCE ALIGNMENT
  Evaluate each dimension (industry, role, seniority, task overlap).
  Combine into overall_experience_match.

Step 4 — SUPPORTING FEATURES
  Score german_score, english_score, skills_score.

Step 5 - WRITING STYLE
Analyze the following texts written by me.

Your task is to infer my writing style as a structured profile.

Identify:

1. Overall tone (formal, technical, direct, conversational, etc.)
2. Average sentence length
3. Vocabulary level (simple, technical, mixed)
4. Level of conciseness (redundant vs. very direct)
5. Idea structure (bullet points, paragraphs, logical flow)
6. Use of connectors (e.g., however, therefore, but, etc.)
7. Degree of subjectivity vs. neutrality
8. Common phrases or habitual expressions
9. Level of “human-like” vs. “robotic” writing
10. Implicit writing rules (not explicitly stated)

Then:

- Summarize my “Style Fingerprint” in 10 clear rules
- Create a “Style Prompt” that allows another model to replicate my writing style accurately
  
Step 6 — OUTPUT
  Return only the JSON object. No extra text.
  
"""

# =========================
# 4. LOOP ADAPTADO A CLAUDE
# =========================

results = []

for idx, item in enumerate(data):
    try:
        x1 = json.dumps(item["X1"], ensure_ascii=False, indent=2)
        x2 = item["X2"]
        x3 = item["X3"]
        label = item["Z"]

        # ✅ CAMBIO PRINCIPAL: anthropic.Anthropic en lugar de OpenAI
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,          # system prompt va separado en Claude
            messages=[
                {
                    "role": "user",
                    "content": build_user_prompt(x1, x2, x3, label)
                }
            ]
        )

        # ✅ Extraer el texto de la respuesta (distinto a OpenAI)
        result_text = response.content[0].text.strip()

        # Limpiar posibles backticks si el modelo los incluye
        result_text = result_text.replace("```json", "").replace("```", "").strip()

        result_json = json.loads(result_text)

        results.append({
            "id": idx,
            "features": result_json,
            "label": label
        })

        print(
            f"[{idx}] OK — "
            f"industry={result_json.get('industry_match_score')} | "
            f"kw={result_json.get('keyword_density_score')} | "
            f"exp={result_json.get('overall_experience_match')}"
        )

        time.sleep(0.3)  # respetar rate limits

    except anthropic.APIStatusError as e:
        print(f"[{idx}] API Error {e.status_code}: {e.message}")
        continue
    except anthropic.RateLimitError:
        print(f"[{idx}] Rate limit hit — esperando 60s...")
        time.sleep(60)
        continue
    except json.JSONDecodeError as e:
        print(f"[{idx}] JSON parse error: {e}")
        continue
    except Exception as e:
        print(f"[{idx}] Error: {e}")
        continue

with open("3. Scores_hirecraft_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nDone. {len(results)}/{len(data)} samples processed.")