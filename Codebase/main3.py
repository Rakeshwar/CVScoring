"""Transparent, requirement-based CV ranking with two hosted Gemma models."""

import argparse
import json
import os
import re
import sys
from pathlib import Path


SUPPORTED_FILES = {".txt", ".md", ".text", ".pdf", ".docx"}
GEMINI_CLIENT = None


def read_document(path):
    """Read text documents or extract text from PDF and DOCX files."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".text"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        try:
            import pdfplumber
        except ImportError as error:
            raise RuntimeError("Install PDF support with: python3 -m pip install pdfplumber") from error
        with pdfplumber.open(path) as document:
            return "\n".join(page.extract_text() or "" for page in document.pages)
    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as error:
            raise RuntimeError("Install DOCX support with: python3 -m pip install python-docx") from error
        return "\n".join(paragraph.text for paragraph in Document(path).paragraphs)
    raise ValueError(f"Unsupported file type: {path.name}")


def extract_json(text):
    """Parse a JSON object from model output, including fenced JSON replies."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            raise ValueError(f"Model did not return a JSON object: {text[:1000]}")
        return json.loads(match.group(0))


def gemma_generate(model, prompt):
    """Request JSON-formatted text from a hosted Gemma model using Gemini API."""
    from google.genai import types

    response = GEMINI_CLIENT.models.generate_content(
        model=model,
        contents=prompt + "\n\nReturn only one valid JSON object. Do not use markdown fences.",
        config=types.GenerateContentConfig(temperature=0),
    )
    if not response.text:
        raise RuntimeError(f"{model} returned an empty response")
    return extract_json(response.text)


def parse_job_description(model, job_text, refinements=""):
    """Extract normalized job requirements, importance, and key responsibilities."""
    prompt = """Extract a structured hiring rubric from the job description. Include concrete,
job-related skills, experience, education, certifications, and responsibilities. Combine
duplicates. Give each requirement a priority weight from 1 (low) to 5 (essential).
Return JSON with keys role_title (string), summary (string), requirements (array of objects
with id, requirement, priority), and keywords (array of strings). Do not add criteria that
are not supported by the description. Treat the refinement instructions as user-provided
criteria to incorporate when relevant.

JOB DESCRIPTION:\n%s\n\nUSER REFINEMENTS:\n%s""" % (job_text[:18000], refinements[:4000] or "None")
    parsed = gemma_generate(model, prompt)
    if not parsed.get("requirements"):
        raise ValueError("The job description parser returned no requirements")
    return parsed


def parse_resume(model, cv_text):
    """Convert a resume into a normalized profile before matching it to the job."""
    prompt = """Extract only information explicitly stated in this resume. Return JSON with
candidate_summary (string), skills (array of strings), experience (array of objects with
job_title, employer, dates, and relevant_details), education (array of strings),
certifications (array of strings), projects (array of strings), and achievements (array
of strings). Do not infer missing details or protected characteristics. Use empty arrays
when a category is not present.

RESUME:\n%s""" % cv_text[:22000]
    profile = gemma_generate(model, prompt)
    for key in ("skills", "experience", "education", "certifications", "projects", "achievements"):
        profile.setdefault(key, [])
    profile.setdefault("candidate_summary", "")
    return profile


def evaluate_candidate(model, requirements, cv_text, resume_profile):
    """Score each requirement and cite supporting resume evidence."""
    rubric = [{"id": item["id"], "requirement": item["requirement"],
               "priority": item["priority"]} for item in requirements]
    prompt = """Assess this resume against every requirement in the supplied rubric.
Return JSON with keys requirement_scores (one object for every requirement, with id,
score from 0 to 100, evidence as a short exact quote from the resume or 'No evidence found',
and explanation), overall_assessment (string), strengths (array), and gaps (array).
Only score documented evidence. Do not infer protected traits. A lack of evidence means
the match cannot be confirmed; do not invent qualifications. Do not include requirements
not in the rubric.

RUBRIC:\n%s\n\nSTRUCTURED RESUME PROFILE:\n%s\n\nORIGINAL RESUME (use only for exact evidence quotes):\n%s""" % (
        json.dumps(rubric, ensure_ascii=False), json.dumps(resume_profile, ensure_ascii=False), cv_text[:22000])
    result = gemma_generate(model, prompt)
    scores = result.get("requirement_scores", [])
    indexed = {str(item.get("id")): item for item in scores}
    normalized = []
    for requirement in requirements:
        item = indexed.get(str(requirement["id"]), {})
        score = max(0.0, min(100.0, float(item.get("score", 0))))
        normalized.append({"id": requirement["id"], "requirement": requirement["requirement"],
                           "priority": requirement["priority"], "score": score,
                           "evidence": item.get("evidence", "No evidence found"),
                           "explanation": item.get("explanation", "No explanation returned")})
    total_weight = sum(max(1, min(5, int(item["priority"]))) for item in normalized)
    weighted_score = sum(item["score"] * max(1, min(5, int(item["priority"])))
                         for item in normalized) / total_weight
    return {"score": round(weighted_score, 2), "requirements": normalized,
            "overall_assessment": result.get("overall_assessment", ""),
            "strengths": result.get("strengths", []), "gaps": result.get("gaps", [])}


def rank_candidates(cv_paths, job_rubric, model_names, required_skills=None):
    """Evaluate every candidate with both models and aggregate requirement scores."""
    rankings = []
    for path in cv_paths:
        print(f"Evaluating {path.name}...", file=sys.stderr)
        cv_text = read_document(path)
        resume_profile = parse_resume(model_names[0], cv_text)
        analyses = {model: evaluate_candidate(model, job_rubric["requirements"], cv_text, resume_profile)
                    for model in model_names}
        average = round(sum(item["score"] for item in analyses.values()) / len(analyses), 2)
        profile_terms = json.dumps(resume_profile, ensure_ascii=False).casefold()
        if required_skills and not all(skill.casefold() in profile_terms for skill in required_skills):
            continue
        rankings.append({"candidate": path.name, "score": average, "resume_profile": resume_profile,
                         "model_analyses": analyses})
    return sorted(rankings, key=lambda item: item["score"], reverse=True)


def print_rankings(rankings, job_rubric):
    """Print candidate scores and auditable requirement evidence to the terminal."""
    print(f"\nRole: {job_rubric.get('role_title', 'Not specified')}")
    print("Ranking uses a priority-weighted average of requirement scores from both models.\n")
    for rank, candidate in enumerate(rankings, 1):
        print(f"{rank}. {candidate['candidate']} - {candidate['score']:.2f}/100")
        for model, analysis in candidate["model_analyses"].items():
            print(f"   {model}: {analysis['score']:.2f}/100 - {analysis['overall_assessment']}")
            for item in analysis["requirements"]:
                print(f"      [{item['score']:.0f}] {item['requirement']} | Evidence: {item['evidence']}")
            if analysis["gaps"]:
                print("      Gaps: " + "; ".join(map(str, analysis["gaps"])))
        print()


def main():
    """Run CV ranking, optionally accept rubric refinements, and save results."""
    global GEMINI_CLIENT
    parser = argparse.ArgumentParser(description="Rank CVs with two hosted Gemma models.")
    parser.add_argument("--job", default="./job_description.pdf", help="Job description path")
    parser.add_argument("--cvs", default="./cvs", help="Folder containing candidate CV documents")
    parser.add_argument("--output", default="./rankings.json", help="JSON results path")
    parser.add_argument("--interactive", action="store_true",
                        help="Prompt for additional job criteria and rerank interactively")
    parser.add_argument("--require-skill", action="append", default=[],
                        help="Keep only CVs whose extracted profile mentions this skill; repeat as needed")
    args = parser.parse_args()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        parser.error("Set GEMINI_API_KEY to a Google AI Studio API key")
    models = [os.getenv("GEMMA_MODEL1", "gemma-4-26b-a4b-it"),
              os.getenv("GEMMA_MODEL2", "gemma-4-31b-it")]
    job_path, cv_dir = Path(args.job), Path(args.cvs)
    if not job_path.is_file() or not cv_dir.is_dir():
        parser.error("--job must be a file and --cvs must be a folder")
    cv_paths = sorted(path for path in cv_dir.iterdir()
                      if path.is_file() and path.suffix.lower() in SUPPORTED_FILES)
    if not cv_paths:
        parser.error("No supported CV documents found in the CV folder")
    try:
        from google import genai
    except ImportError as error:
        raise RuntimeError("Install the Gemini SDK: python3 -m pip install google-genai") from error
    GEMINI_CLIENT = genai.Client(api_key=api_key)
    job_text = read_document(job_path)
    refinements = ""
    while True:
        print(f"Extracting job requirements with {models[0]}...", file=sys.stderr)
        rubric = parse_job_description(models[0], job_text, refinements)
        print("Job requirements:")
        for requirement in rubric["requirements"]:
            print(f"- (priority {requirement['priority']}/5) {requirement['requirement']}")
        rankings = rank_candidates(cv_paths, rubric, models, args.require_skill)
        print_rankings(rankings, rubric)
        Path(args.output).write_text(json.dumps({"job_rubric": rubric, "rankings": rankings},
                                               indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Full results saved to {args.output}")
        if not args.interactive:
            break
        refinement = input("Optional criteria refinement (Enter to finish): ").strip()
        if not refinement:
            break
        refinements = (refinements + "\n" + refinement).strip()
    GEMINI_CLIENT.close()


if __name__ == "__main__":
    main()
