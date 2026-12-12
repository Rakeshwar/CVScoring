"""Rank candidate CVs against a job description using two independent LLMs."""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

_LOCAL_MODELS = {}


def read_document(path):
    """Read plain text or extract text from PDF/DOCX files when dependencies exist."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".text"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        try:
            import pdfplumber
        except ImportError as error:
            raise RuntimeError("PDF support requires pdfplumber: python -m pip install pdfplumber") from error
        with pdfplumber.open(path) as document:
            return "\n".join(page.extract_text() or "" for page in document.pages)
    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as error:
            raise RuntimeError("DOCX support requires python-docx: python -m pip install python-docx") from error
        return "\n".join(paragraph.text for paragraph in Document(path).paragraphs)
    raise ValueError(f"Unsupported file type: {path.name}")


def call_model(name, endpoint, api_key, model, job_description, cv_text, backend="api"):
    """Ask one OpenAI-compatible chat completion endpoint for a scored evaluation."""
    prompt = """Evaluate this CV for the job. Return ONLY JSON with keys score (0-100),
strengths (array of short strings), gaps (array of short strings), and rationale (string).
Score job-relevant skills, experience, education, and evidence. Do not infer protected
characteristics. Treat missing evidence as unknown, not as a negative personal trait.

JOB DESCRIPTION:\n%s\n\nCV:\n%s""" % (job_description[:18000], cv_text[:22000])
    if backend == "transformers":
        try:
            from transformers import pipeline
        except ImportError as error:
            raise RuntimeError("Local models require transformers and torch: python -m pip install transformers torch accelerate") from error
        if model not in _LOCAL_MODELS:
            _LOCAL_MODELS[model] = pipeline("text-generation", model=model, device_map="auto", torch_dtype="auto")
        generator = _LOCAL_MODELS[model]
        messages = [{"role": "user", "content": prompt + "\n\nReturn only the JSON object."}]
        generated = generator(messages, max_new_tokens=700, do_sample=False, return_full_text=False)
        content = generated[0]["generated_text"]
        if isinstance(content, list):
            content = content[-1].get("content", "")
        match = re.search(r"\{[\s\S]*\}", content)
        if not match:
            raise RuntimeError(f"{name} returned no JSON object")
        result = json.loads(match.group(0))
        score = float(result["score"])
        if not 0 <= score <= 100:
            raise ValueError("score must be between 0 and 100")
        return {"model": name, "score": score, "strengths": result.get("strengths", []),
                "gaps": result.get("gaps", []), "rationale": result.get("rationale", "")}

    payload = json.dumps({"model": model, "temperature": 0,
        "messages": [{"role": "user", "content": prompt + "\n\nReturn only a valid JSON object."}]}).encode("utf-8")
    request = urllib.request.Request(endpoint, data=payload, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {api_key}"
    })
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            data = json.loads(response.read().decode("utf-8"))
        message = data["choices"][0]["message"]
        content = message.get("content") or ""
        content = content.strip()
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", content)
            if not match:
                preview = json.dumps(message, ensure_ascii=False)[:1500]
                raise RuntimeError(f"{name} returned no parseable JSON. Response: {preview}")
            try:
                result = json.loads(match.group(0))
            except json.JSONDecodeError as error:
                raise RuntimeError(f"{name} returned malformed JSON: {content[:1500]}") from error
        score = float(result["score"])
        if not 0 <= score <= 100:
            raise ValueError("score must be between 0 and 100")
        return {"model": name, "score": score, "strengths": result.get("strengths", []),
                "gaps": result.get("gaps", []), "rationale": result.get("rationale", "")}
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{name} evaluation failed: HTTP {error.code}: {details}") from error
    except (urllib.error.URLError, KeyError, TypeError, json.JSONDecodeError, ValueError) as error:
        raise RuntimeError(f"{name} evaluation failed: {error}") from error


def main():
    """Load candidate files, collect two model evaluations, and print ranked results."""
    parser = argparse.ArgumentParser(description="Rank CVs against a job description with two LLMs.")
    parser.add_argument("--job", default="./job_description.pdf", help="Path to job description (default: ./job_description.pdf)")
    parser.add_argument("--cvs", default="./cvs", help="Folder containing CVs (default: ./cvs)")
    parser.add_argument("--output", help="Optional JSON output path")
    args = parser.parse_args()

    configs = [
        ("LLM 1", os.getenv("LLM1_ENDPOINT", "https://router.huggingface.co/v1/chat/completions"), os.getenv("LLM1_API_KEY", os.getenv("HF_TOKEN")), os.getenv("LLM1_MODEL", "Qwen/Qwen3-8B"), os.getenv("LLM1_BACKEND", "api")),
        ("LLM 2", os.getenv("LLM2_ENDPOINT", "https://router.huggingface.co/v1/chat/completions"), os.getenv("LLM2_API_KEY", os.getenv("HF_TOKEN")), os.getenv("LLM2_MODEL", "meta-llama/Llama-3.1-8B-Instruct"), os.getenv("LLM2_BACKEND", "api")),
    ]
    for name, endpoint, key, model, backend in configs:
        if not model or (os.getenv(f"LLM{1 if name == 'LLM 1' else 2}_BACKEND", "api") != "transformers" and not all((endpoint, key))):
            parser.error(f"Configure {name} model; API mode also requires its endpoint and API key")
    job_path = Path(args.job)
    cv_dir = Path(args.cvs)
    if not job_path.is_file() or not cv_dir.is_dir():
        parser.error("--job must be a file and --cvs must be a folder")
    cv_paths = sorted(p for p in cv_dir.iterdir() if p.is_file() and p.suffix.lower() in
                      {".txt", ".md", ".text", ".pdf", ".docx"})
    if not cv_paths:
        parser.error("No supported CV files found in --cvs")

    job = read_document(job_path)
    rankings = []
    for path in cv_paths:
        print(f"Evaluating {path.name}...", file=sys.stderr)
        cv_text = read_document(path)
        evaluations = [call_model(*config[:4], job, cv_text, backend=config[4]) for config in configs]
        rankings.append({"candidate": path.name, "score": round(sum(e["score"] for e in evaluations) / len(evaluations), 2),
                         "evaluations": evaluations})
    rankings.sort(key=lambda item: item["score"], reverse=True)
    for rank, item in enumerate(rankings, 1):
        print(f"{rank}. {item['candidate']} — {item['score']:.2f}/100")
        for evaluation in item["evaluations"]:
            print(f"   {evaluation['model']}: {evaluation['score']:.1f}/100 — {evaluation['rationale']}")
    if args.output:
        Path(args.output).write_text(json.dumps(rankings, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
