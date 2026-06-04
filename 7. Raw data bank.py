import json

# =========================
# LOAD DATA
# =========================
with open("2. Structured Dataset.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# =========================
# BUILD SECTION BLOCKS
# =========================

blocks = {
    "PROFILES": [],
    "EXPERIENCES": [],
    "SKILLS": [],
    "CERTIFICATIONS": [],
    "LANGUAGES": [],
    "COVER_LETTERS": [],
    "JOBS": []
}

for idx, item in enumerate(data):
    x1 = item.get("X1", {})
    x2 = item.get("X2", "").strip()
    x3 = item.get("X3", {})
    label = item.get("Z", "?")

    # --- PROFILE ---
    blocks["PROFILES"].append(f"""
[ID:{idx} | LABEL:{label}]
{x1.get('profile', '').strip()}
""".strip())

    # --- EXPERIENCE ---
    exp_lines = [f"[ID:{idx} | LABEL:{label}]"]
    for company, bullets in x1.get("experience", {}).items():
        clean = [b.strip() for b in bullets if b.strip() and b.strip() != "-"]
        if clean:
            exp_lines.append(f"  [{company.upper()}]")
            for b in clean:
                exp_lines.append(f"    {b}")
    blocks["EXPERIENCES"].append("\n".join(exp_lines))

    # --- SKILLS ---
    blocks["SKILLS"].append(f"""
[ID:{idx} | LABEL:{label}]
{x1.get('skills', '').strip()}
""".strip())

    # --- CERTIFICATIONS ---
    blocks["CERTIFICATIONS"].append(f"""
[ID:{idx} | LABEL:{label}]
{x1.get('certifications', '').strip()}
""".strip())

    # --- LANGUAGES ---
    blocks["LANGUAGES"].append(f"""
[ID:{idx} | LABEL:{label}]
{x1.get('languages', '').strip()}
""".strip())

    # --- COVER LETTER ---
    cl = x2 if x2 and x2 != "-" else "[NO COVER LETTER]"
    blocks["COVER_LETTERS"].append(f"""
[ID:{idx} | LABEL:{label}]
{cl}
""".strip())

    # --- JOB ---
    blocks["JOBS"].append(f"""
[ID:{idx} | LABEL:{label}]
Company:  {x3.get('company', '').strip()}
Position: {x3.get('position', '').strip()}
Description:
{x3.get('job_description', '').strip()}
""".strip())


# =========================
# BUILD MASTER DOCUMENT
# =========================
separator = "\n" + "="*60 + "\n"

master = ""
for section_name, entries in blocks.items():
    master += f"\n{'#'*60}\n"
    master += f"### SECTION: {section_name} ({len(entries)} records)\n"
    master += f"{'#'*60}\n\n"
    master += separator.join(entries)
    master += "\n\n"

# =========================
# SAVE OUTPUT
# =========================

# TXT — para inspección visual
with open("databank_sections.txt", "w", encoding="utf-8") as f:
    f.write(master)

# JSON — para uso programático por sección
with open("7. Databank_sections.json", "w", encoding="utf-8") as f:
    json.dump(blocks, f, indent=2, ensure_ascii=False)

# =========================
# PREVIEW
# =========================
print(f"✅ {len(data)} records procesados en 7 secciones.")
print("\n--- PREVIEW: PROFILES (primeros 2) ---")
for p in blocks["PROFILES"][:2]:
    print(p)
    print("-" * 40)

print("\n--- PREVIEW: EXPERIENCES (primero) ---")
print(blocks["EXPERIENCES"][0])

print("\n--- PREVIEW: SKILLS (primeros 2) ---")
for s in blocks["SKILLS"][:2]:
    print(s)
    print("-" * 40)