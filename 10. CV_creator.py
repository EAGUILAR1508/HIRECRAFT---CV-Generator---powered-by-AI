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
MODEL = "claude-opus-4-5"

# =======================================
# 2. LOAD INPUTS
# =======================================
with open("8. CV_Optimization_Report.json", "r", encoding="utf-8") as f:
    insights = json.load(f)

with open("5. Candidate_Master_Bank.json", "r", encoding="utf-8") as f:
    master_bank = json.load(f)

# =======================================
# 3. TARGET JOB DESCRIPTION
# =======================================
# Paste the JD here or load from file
TARGET_JD = """
Company: Eberspächer
Position: Key Account Manager (m/w/d)

Ob Fahrzeugheizungen, Klimasysteme, Fahrzeugelektronik oder Abgastechnik: Als einer der führenden Systementwickler und -lieferanten der globalen Automobilindustrie steht die Eberspächer Gruppe für bahnbrechende Lösungen. Sie wollen die Mobilität von morgen mitgestalten? In einem innovativen Familienunternehmen mit über 10.000 Mitarbeitenden? Bei uns können und dürfen Sie. Denn wir sind beständig auf Zukunftskurs. Das bedeutet für Sie: spannende Aufgabengebiete, jede Menge Spielräume und vielfältige Entwicklungsmöglichkeiten.

Key Account Manager (m/w/d)

Climate Control Systems, Renningen bei Stuttgart

Ihre Chancen:

Sie sind für die Umsetzung der Vertriebsziele gemäß unserer strategischen Ausrichtung des EMEA-Vertriebsraums verantwortlich.
Sie betreiben Neuakquisitionen in der wachstumsstarken EMEA-Region und entwickeln nachhaltig und erfolgreich bestehende Accounts weiter.
Für Ihren Kundenstamm entwickeln Sie zielgerichtete Strategien und setzen diese professionell um.
Sowohl die Erstellung von kurz- und langfristigen Planungen als auch rollierende Prognosen bezogen auf Ihren Kundenstamm gehen Ihnen einfach von der Hand.
Für Ihre Kunden sind Sie das Zugpferd der Aktivitäten mit unserer Business Unit und übernehmen gerne die Führung.
Ebenso gehört die Teilnahme an Messebesuchen weltweit auch zu Ihrem Aufgabengebiet.
Ihr Profil:

Erfolgreich abgeschlossenes Hochschulstudium mit betriebswirtschaftlichem oder technischem Schwerpunkt.
Mehrjährige Erfahrung im Vertrieb oder vertriebsnahen Bereich.
Überzeugende und vertrauensvolle Persönlichkeit mit unternehmerischem Denken und Handeln. 
Hohes Maß an Eigeninitiative gepaart mit Motivation und Reisebereitschaft.
Organisationstalent mit hohem Fokus auf eine authentische Kundenorientierung und analytischen Fähigkeiten.
Gute Kenntnisse der Omnibusbranche wünschenswert.
Fließend Deutsch und Englisch.
Stellen ID
35254
Veröffentlicht
08.04.2026
Zielgruppe
Direkteinstieg für Berufserfahrene und Berufseinsteiger
Tätigkeitsbereich
Marketing & Unternehmenskommunikation,
Projektmanagement,
Vertrieb...
Standort
Renningen
Division
Climate Control Systems
Bei uns starten Sie in einem global vernetzten Team mit flachen Hierarchien und Gestaltungsspielraum, der Ihnen Chancen zu Ihrer persönlichen (Weiter-)Entwicklung bietet. Großen Wert legen wir auf unsere Werte: Vertrauen, Respekt und Toleranz - welche wir nicht nur in unserem Leitbild verankert haben, sondern auch gemeinsam Leben. Unser positives Betriebsklima ermöglicht es Ihnen, sich schnell bei uns einzufinden und sich wohlzufühlen. Wir bieten eine Vielzahl an Benefits, untenstehend finden Sie hierzu eine gekürzte Auswahl. Unserer Meinung nach ist es jedoch das Wichtigste, Spaß im Team zu haben und sich weiterentwickeln zu können. Und hierauf legen wir mithilfe modernen HR-Prozesse und Tools großen Wert. Bewerben Sie sich und werden Sie Teil unseres #TeamE!

"""

# =======================================
# 4. PROMPTS
# =======================================

SYSTEM_PROMPT = """
You are an expert CV writer and ATS optimization specialist.

You receive three inputs:
1. INSIGHTS: Data-driven ATS analysis with score thresholds, keyword patterns, 
   rejection patterns, success patterns, CV recommendations, and cover letter tactics
2. MASTER_BANK: The candidate's full consolidated experience bank with all bullet 
   points in EN and DE, skills, certifications, profile statements, and languages
3. TARGET_JD: The specific job description to optimize the CV for

Your job is to generate a complete, ATS-optimized CV tailored to the TARGET_JD.

========================================================
CV GENERATION RULES
========================================================

LANGUAGE SELECTION:
- Detect the language of the TARGET_JD
- If JD is in German → output all CV sections in German (bullets_DE)
- If JD is in English → output all CV sections in English (bullets_EN)
- If JD is bilingual → prefer German

PROFILE SUMMARY:
- Select 2-3 background_statements most relevant to the JD industry
- Select 3 skill_statements that match JD requirements
- Select 1 interest_statement aligned with JD focus
- Select 2 strength_statements that mirror JD soft skill requirements
- Combine into a single 4-6 sentence paragraph with a natural, fluent similar to the following text 
- Must include: Executive MBA

EXPERIENCE SECTION:
- Include ALL companies: CARIAD, AUDI, SKF, RPT
- For each company, SELECT only bullets that are relevant to the JD
  (do not include all bullets — select 3-4 per company maximum)
- Prioritize bullets that contain keywords from the JD
- Prioritize bullets with quantified achievements (USD, %, timeframes)
- At least 1 bullet per company must contain a quantified result, rephrase it using the key words relevant of the JD
- Add any missing high-leverage keywords from insights naturally into 
  bullet descriptions if the experience genuinely supports it

SKILLS SECTION:
- Group by: Office Tools | Programming | Data & BI | CRM/ERP | Languages
- Include all skills from master_bank that appear in JD or matched_keywords
- Add any top_10_missing_high_leverage skills if candidate has adjacent experience
- Flag new additions with a comment in the JSON (do not show in CV output)


LANGUAGES SECTION:
- German: C1
- English: C1
- Spanish: Native

COVER LETTER:
- Generate a tailored cover letter for the TARGET_JD
- Apply ALL cover_letter_tactics from insights
- Use personalization_tactics_label1 as style reference
- Open with recruiter name placeholder if not available: "Sehr geehrte Damen und Herren" or "Dear Hiring Team"
- Must name the company in paragraph 1
- Must reference Silicon Valley / MBA immersion
- Must include 3-5 exact phrases from the JD
- Length: 4 paragraphs maximum

========================================================
ATS SCORING TARGETS
========================================================
Based on insights, the generated CV must aim for:
- industry_match_score >= 0.72 (critical threshold)
- keyword_density_score >= 0.65 (critical threshold)
- overall_experience_match >= 0.65 (critical threshold)
- skills_score >= 0.65 (critical threshold)

========================================================
OUTPUT FORMAT
========================================================
Return ONLY a valid JSON object. No markdown, no backticks, no explanation.

{
  "cv": {
    "language": "DE or EN",
    "profile_summary": "",
    "experience": [
      {
        "company": "",
        "role": "",
        "period": "",
        "bullets": []
      }
    ],
    "education": [
      {
        "degree": "",
        "institution": "",
        "period": "",
        "notes": ""
      }
    ],
    "certifications": [],
    "skills": {
      "office_tools": [],
      "programming": [],
      "data_bi": [],
      "crm_erp": [],
      "methodologies": [],
      "languages": []
    },
    "keywords_added_for_ats": []
  },
  "cover_letter": {
    "language": "DE or EN",
    "subject_line": "",
    "body": "",
    "jd_phrases_used": [],
    "tactics_applied": []
  },
  "ats_projection": {
    "industry_match_score_estimated": 0.0,
    "keyword_density_score_estimated": 0.0,
    "overall_experience_match_estimated": 0.0,
    "skills_score_estimated": 0.0,
    "german_score": 0.6,
    "english_score": 0.8,
    "matched_keywords_projected": [],
    "missing_keywords_projected": [],
    "notes": ""
  }
}
"""


def build_user_prompt(insights: dict, master_bank: dict, target_jd: str) -> str:
    return f"""
========================================================
INPUT 1 — ATS INSIGHTS
========================================================
{json.dumps(insights, indent=2, ensure_ascii=False)}

========================================================
INPUT 2 — CANDIDATE MASTER BANK
========================================================
{json.dumps(master_bank, indent=2, ensure_ascii=False)}

========================================================
INPUT 3 — TARGET JOB DESCRIPTION
========================================================
{target_jd}

========================================================
TASK
========================================================
Generate the optimized CV and cover letter for this specific JD.

CRITICAL CONSTRAINTS:
- Select bullets from master_bank — do NOT invent new experience
- Only add keywords that the candidate genuinely demonstrates
- The ats_projection must be honest — do not inflate scores
- cover_letter.tactics_applied must list which of the 5 tactics were used
- keywords_added_for_ats must list any keyword additions made to existing bullets
- Return only the JSON object. No extra text.
"""


# =======================================
# 5. API CALL
# =======================================
print(f"Generating optimized CV for target JD...")

response = client.messages.create(
    model=MODEL,
    max_tokens=8192,
    system=SYSTEM_PROMPT,
    messages=[
        {
            "role": "user",
            "content": build_user_prompt(insights, master_bank, TARGET_JD)
        }
    ]
)

# =======================================
# 6. PARSE + VALIDATE
# =======================================
raw = response.content[0].text.strip()
raw = raw.replace("```json", "").replace("```", "").strip()

try:
    cv_output = json.loads(raw)
except json.JSONDecodeError as e:
    print(f"JSON parse error: {e}")
    print("Raw response preview:")
    print(raw[:500])
    raise

# =======================================
# 7. SAVE
# =======================================
OUTPUT_FILE = "6. CV_Optimized_Output.json"

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(cv_output, f, indent=2, ensure_ascii=False)

print(f"Done. Optimized CV saved to {OUTPUT_FILE}")

# Quick summary
cv = cv_output.get("cv", {})
cl = cv_output.get("cover_letter", {})
ats = cv_output.get("ats_projection", {})

print(f"\nCV Language: {cv.get('language')}")
print(f"Companies included: {[e['company'] for e in cv.get('experience', [])]}")
print(f"\nATS Projection:")
print(f"  industry_match:  {ats.get('industry_match_score_estimated')}")
print(f"  keyword_density: {ats.get('keyword_density_score_estimated')}")
print(f"  experience_match:{ats.get('overall_experience_match_estimated')}")
print(f"  skills_score:    {ats.get('skills_score_estimated')}")
print(f"\nCover letter tactics applied: {cl.get('tactics_applied')}")
print(f"JD phrases used: {cl.get('jd_phrases_used')}")
print(f"Keywords added for ATS: {cv.get('keywords_added_for_ats')}")