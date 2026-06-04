import pandas as pd
import json
import re

# =========================
# CONFIG
# =========================
INPUT_FILE = "1. Application Bank.csv"
OUTPUT_FILE = "2. Structured Dataset.json"

# =========================
# HELPERS
# =========================

def split_bullets(text):
    if not isinstance(text, str):
        return []
    text = text.replace("\r", "\n")
    parts = re.split(r"\n|•|- ", text)
    return [p.strip() for p in parts if p.strip()]


def clean_text(text):
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def build_x1(row):
    """CV representation"""
    return {
        "profile": clean_text(row.get("Über mich", "")),
        "experience": {
            "cariad": split_bullets(row.get("CARIAD Exp.", "")),
            "audi": split_bullets(row.get("AUDI Exp.", "")),
            "skf": split_bullets(row.get("SKF Exp.", "")),
            "rpt": split_bullets(row.get("RPT Exp.", ""))
        },
        "skills": clean_text(row.get("Kompetenzen", "")),
        "certifications": clean_text(row.get("Zertifikate", "")),
        "references": clean_text(row.get("Referenzen", "")),
        "languages": f"German: {row.get('German level','')} | English: {row.get('English level','')}"
    }


def build_x2(row):
    """Cover letter representation"""
    return clean_text(row.get("Cover Letter", ""))


def build_x3(row):
    """Job context representation"""
    return {
        "company": clean_text(row.get("Company", "")),
        "job_description": clean_text(row.get("Job Description", "")),
        "position": clean_text(row.get("Position name", ""))
    }


# =========================
# LOAD DATA
# =========================
df = pd.read_csv(INPUT_FILE)

df = df.drop(columns=["Date"], errors="ignore")
df = df.rename(columns={"Result of the application": "Label"})
df = df.fillna("")

# =========================
# TRANSFORM
# =========================
dataset = []

for _, row in df.iterrows():

    label = row.get("Label", "")

    sample = {
        "X1": build_x1(row),
        "X2": build_x2(row),
        "X3": build_x3(row),

        "Z": int(label) if str(label).strip().isdigit() else 0
    }

    dataset.append(sample)

# =========================
# SAVE JSON
# =========================
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(dataset, f, indent=2, ensure_ascii=False)

print(f"Dataset estructurado generado → {OUTPUT_FILE}")