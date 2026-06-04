# writing_style_compiler.py

import json

class WritingStyleCompiler:
    """
    Takes CV_Optimization_Report.json as input,
    extracts ALL writing style signals,
    and compresses them into a single STYLE PROMPT
    for downstream CV generation agents.
    """

    def __init__(self, insights: dict):
        self.insights = insights
        self.compiled_styles = self._collect_styles()

    # =========================================================
    # 1. COLLECT ALL STYLE-RELATED SIGNALS (NO INFERENCE)
    # =========================================================
    def _collect_styles(self):
        styles = []

        # Direct writing style field (if exists)
        if self.insights.get("writing_style"):
            styles.append(self.insights["writing_style"])

        # CV recommendations style hints
        for rec in self.insights.get("cv_recommendations", []):
            if isinstance(rec, dict) and rec.get("writing style"):
                styles.append(rec["writing style"])

        # Cover letter tactics (style behavior signals)
        for tactic in self.insights.get("cover_letter_tactics", []):
            if isinstance(tactic, dict) and tactic.get("tactic"):
                styles.append(tactic["tactic"])

        # Success patterns (implicit stylistic signals)
        for sp in self.insights.get("success_patterns", []):
            if isinstance(sp, dict) and sp.get("description"):
                styles.append(sp["description"])

        return styles

    # =========================================================
    # 2. FINAL COMPRESSED STYLE PROMPT (MAIN OUTPUT)
    # =========================================================
    def get_style_prompt(self):
        return f"""
========================================================
WRITING STYLE INSTRUCTION (COMPRESSED STYLE ENGINE)
========================================================

You must write ALL outputs (CV + cover letter) using the following writing style signals:

{json.dumps(self.compiled_styles, indent=2, ensure_ascii=False)}

========================================================
STYLE EXECUTION RULES:
========================================================
- Treat ALL signals above as a SINGLE unified writing identity
- Do NOT reinterpret, summarize, or generalize
- Preserve tone consistency across all sections
- Prioritize clarity, impact, and ATS alignment simultaneously
- Every bullet must reflect this writing style implicitly
- Avoid generic phrasing not reflected in the signals above
========================================================
"""

    # =========================================================
    # 3. OPTIONAL DEBUG OUTPUT (NOT USED BY GENERATOR)
    # =========================================================
    def get_raw(self):
        return self.compiled_styles