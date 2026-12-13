"""Rank CV documents against a job description using two Gemini models."""

import argparse
import json
import os
import re
import sys
from pathlib import Path


def read_document(path):
    """Read supported text documents and extract PDF or DOCX text."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".text"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        try:
            import pdfplumber
        except ImportError as error:
            raise RuntimeError("PDF support requires pdfplumber: python3 -m pip install pdfplumber") from error
        with pdfplumber.open(path) as document:
            return "\n".join(page.extract_text() or "" for page in document.pages)
    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as error:
            raise RuntimeError("DOCX support requires python-docx: python3 -m pip install python-docx") from error
        return "\n".join(paragraph.text for paragraph in Document(path).paragraphs)
    raise ValueError(f"Unsupported document format: {path.name}")


def evaluate_cv(client, model, job_description, cv_text):
    """Ask a Gemini model to evaluate one CV and return a validated score object."""
    from google.genai import types

    prompt = """Evaluate this CV against the job description. Return a JSON object with:
score (number from 0 to 100), strengths (array of short strings),
gaps (array of short strings), and rationale (string).
Judge only job-related skills, experience, education, and evidence. Do not infer
protected characteristics. Treat absent evidence as unknown rather than a personal trait.

JOB DESCRIPTION:\n%s\n\nCV:\n%s""" % (job_description[:18000], cv_text[:22000])
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema={
                "type": "OBJECT",
                "properties": {
                    "score": {"type": "NUMBER"},
                    "strengths": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "gaps": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "rationale": {"type": "STRING"},
                },
                "required": ["score", "strengths", "gaps", "rationale"],
            },
        ),
    )
    content = response.text or ""
    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", content)
        if not match:
            raise RuntimeError(f"{model} returned no JSON response: {content[:1000]}")
        result = json.loads(match.group(0))
    score = float(result["score"])
    if not 0 <= score <= 100:
        raise ValueError(f"{model} returned score outside 0-100: {score}")
    return {"model": model, "score": score, "strengths": result["strengths"],
            "gaps": result["gaps"], "rationale": result["rationale"]}


def main():
    """Load inputs, evaluate each CV with both configured Gemini models, and rank."""
    parser = argparse.ArgumentParser(description="Rank CVs with two Gemini models.")
    parser.add_argument("--job", default="./job_description.pdf", help="Job description file (default: ./job_description.pdf)")
    parser.add_argument("--cvs", default="./cvs", help="Folder of CV documents (default: ./cvs)")
    parser.add_argument("--output", help="Optional JSON output file")
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        parser.error("Set GEMINI_API_KEY to a Google AI Studio API key")
    models = [os.getenv("GEMINI_MODEL1", "gemini-3.8-flash"),
              os.getenv("GEMINI_MODEL2", "gemini-3.5-flash-lite")]
    job_path, cv_dir = Path(args.job), Path(args.cvs)
    if not job_path.is_file() or not cv_dir.is_dir():
        parser.error("--job must be a file and --cvs must be a folder")
    cv_paths = sorted(path for path in cv_dir.iterdir() if path.is_file() and path.suffix.lower()
                      in {".txt", ".md", ".text", ".pdf", ".docx"})
    if not cv_paths:
        parser.error("No supported CV documents found in the CV folder")

    try:
        from google import genai
    except ImportError as error:
        raise RuntimeError("Install the Gemini SDK: python3 -m pip install google-genai") from error
    client = genai.Client(api_key=api_key)
    job_description = read_document(job_path)
    rankings = []
    for path in cv_paths:
        print(f"Evaluating {path.name}...", file=sys.stderr)
        cv_text = read_document(path)
        evaluations = [evaluate_cv(client, model, job_description, cv_text) for model in models]
        rankings.append({"candidate": path.name,
                         "score": round(sum(item["score"] for item in evaluations) / len(evaluations), 2),
                         "evaluations": evaluations})
    rankings.sort(key=lambda item: item["score"], reverse=True)
    for rank, item in enumerate(rankings, 1):
        print(f"{rank}. {item['candidate']} - {item['score']:.2f}/100")
        for evaluation in item["evaluations"]:
            print(f"   {evaluation['model']}: {evaluation['score']:.1f}/100 - {evaluation['rationale']}")
    if args.output:
        Path(args.output).write_text(json.dumps(rankings, indent=2, ensure_ascii=False), encoding="utf-8")
    client.close()


if __name__ == "__main__":
    main()
