import re
from io import BytesIO
from typing import Dict, List

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="AI Resume Analyzer API", version="1.0.0")

# Domain skill dictionary (expandable for CyberSec, AI/ML, and Full-Stack)
TECH_SKILLS = {
    "python", "c++", "c", "java", "javascript", "typescript", "sql", "bash", "powershell",
    "fastapi", "react", "tailwind", "node.js", "docker", "linux", "kali linux", "git",
    "pytorch", "tensorflow", "scikit-learn", "onnx", "opencv", "huggingface", "llm",
    "machine learning", "deep learning", "nlp", "computer vision",
    "cybersecurity", "penetration testing", "owasp", "burp suite", "nmap", "wireshark",
    "cryptography", "network security", "sql injection", "xss", "siem", "soc"
}

ACTION_VERBS = {
    "engineered", "built", "developed", "implemented", "automated", "designed",
    "optimized", "deployed", "secured", "analyzed", "reduced", "integrated"
}


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extracts raw text from all pages of an uploaded PDF file."""
    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        pages_text = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages_text).strip()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {exc}")


def extract_skills(text: str) -> set:
    """Finds known technical skills present in text using word-boundary matching."""
    text_lower = text.lower()
    found = set()
    for skill in TECH_SKILLS:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text_lower):
            found.add(skill)
    return found


def calculate_similarity(resume_text: str, job_desc: str) -> float:
    """Computes TF-IDF cosine similarity percentage between resume and job description."""
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([resume_text, job_desc])
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(float(score) * 100, 2)


def audit_resume_quality(resume_text: str) -> Dict:
    """Checks for high-impact CV signals: metrics, links, and strong action verbs."""
    text_lower = resume_text.lower()

    # Check for quantifiable impact (e.g., 95%, <18ms, 3.90 CGPA, 10x)
    metrics = re.findall(r"\b\d+(?:\.\d+)?\s*(?:%|ms|x|k|lpa|cgpa)\b", text_lower)

    # Check for portfolio/profile links
    has_github = "github.com" in text_lower
    has_linkedin = "linkedin.com" in text_lower

    # Check action verbs used
    used_verbs = [verb for verb in ACTION_VERBS if re.search(rf"\b{verb}\b", text_lower)]

    suggestions: List[str] = []
    if len(metrics) < 2:
        suggestions.append("Add more quantifiable metrics (e.g., latency in ms, accuracy %, speedups).")
    if not has_github:
        suggestions.append("Include a clickable GitHub profile or project repository link.")
    if not has_linkedin:
        suggestions.append("Include your LinkedIn profile URL in the header.")
    if len(used_verbs) < 3:
        suggestions.append("Start bullet points with strong engineering action verbs (e.g., Engineered, Automated).")

    return {
        "word_count": len(resume_text.split()),
        "quantified_metrics_found": metrics,
        "has_github": has_github,
        "has_linkedin": has_linkedin,
        "action_verbs_used": used_verbs,
        "improvement_tips": suggestions,
    }


@app.post("/analyze")
async def analyze_resume(
    resume: UploadFile = File(..., description="Resume file in PDF format"),
    job_description: str = Form(..., description="Target Job Description text"),
):
    if not resume.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await resume.read()
    resume_text = extract_text_from_pdf(pdf_bytes)

    if len(resume_text) < 50:
        raise HTTPException(status_code=400, detail="Resume PDF appears empty or image-only (needs OCR).")

    # 1. Semantic/Keyword Similarity Score
    semantic_score = calculate_similarity(resume_text, job_description)

    # 2. Skill Gap Analysis
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(job_description)

    matched_skills = sorted(resume_skills.intersection(jd_skills))
    missing_skills = sorted(jd_skills.difference(resume_skills))

    skill_match_pct = (
        round((len(matched_skills) / len(jd_skills)) * 100, 2) if jd_skills else 100.0
    )

    # Weighted ATS Score (60% skill coverage + 40% TF-IDF text similarity)
    overall_ats_score = round((0.6 * skill_match_pct) + (0.4 * semantic_score), 2)

    # 3. Structural & Impact Audit
    quality_report = audit_resume_quality(resume_text)

    return {
        "overall_ats_score": overall_ats_score,
        "skill_match_percentage": skill_match_pct,
        "tfidf_similarity_percentage": semantic_score,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "extra_skills_on_resume": sorted(resume_skills.difference(jd_skills)),
        "quality_audit": quality_report,
    }


if __name__ == "__main__":
    uvicorn.run("resume_analyzer:app", host="127.0.0.1", port=8001, reload=True)