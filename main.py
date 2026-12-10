import io
import os
from typing import Optional
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

load_dotenv()

app = FastAPI(title="SkillSync AI Backend", version="1.0.0")

# Allow local Next.js dev server and deployed Vercel frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalysisResult(BaseModel):
    match_score: int = Field(description="Overall match percentage from 0 to 100")
    summary: str = Field(description="2-sentence executive summary of candidate fit")
    matching_skills: list[str] = Field(description="Key skills found in both resume and job description")
    missing_skills: list[str] = Field(description="Important job requirements missing or weak in the resume")
    tailored_bullets: list[str] = Field(description="3 high-impact resume bullet points tailored to this job")
    cover_letter_hook: str = Field(description="A strong 2-sentence opening hook for a job application")


def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


@app.get("/")
@app.get("/health")
def health_check():
    return {"status": "ok", "service": "SkillSync AI Backend"}


@app.post("/analyze", response_model=AnalysisResult)
async def analyze_resume(
    job_description: str = Form(...),
    resume_text: Optional[str] = Form(None),
    resume_file: Optional[UploadFile] = File(None),
):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured on the server.")

    extracted_resume = (resume_text or "").strip()

    if resume_file and resume_file.filename:
        if not resume_file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported.")
        file_bytes = await resume_file.read()
        extracted_resume = extract_text_from_pdf(file_bytes)

    if len(extracted_resume) < 50:
        raise HTTPException(
            status_code=400,
            detail="Please provide a valid PDF resume or paste at least 50 characters of resume text.",
        )

    if len(job_description.strip()) < 30:
        raise HTTPException(
            status_code=400,
            detail="Please paste a complete job description (at least 30 characters).",
        )

    prompt = f"""
    You are an expert technical recruiter and career coach specializing in software engineering and tech roles.
    Compare the candidate's resume against the target job description objectively.

    --- RESUME ---
    {extracted_resume[:12000]}

    --- JOB DESCRIPTION ---
    {job_description[:8000]}
    """

    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-flash-latest"]
    last_error = None

    client = genai.Client(api_key=api_key)
    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=AnalysisResult,
                    temperature=0.3,
                ),
            )
            return AnalysisResult.model_validate_json(response.text)
        except Exception as e:
            last_error = e
            continue

    raise HTTPException(status_code=502, detail=f"AI analysis temporarily busy: {str(last_error)}")
