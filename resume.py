# /// script
# requires-python = ">=3.10"
# dependencies = ["fastapi", "uvicorn", "groq", "pydantic", "pypdf", "python-dotenv"]
# ///
"""Resume analyser API using prompt chaining: parse -> match (tool) -> answer.
Key : put GROQ_API_KEY=your_key in a .env file next to this script
Run : uv run app.py   then open http://127.0.0.1:8000/docs
"""
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from groq import Groq
from pydantic import BaseModel, Field
from pypdf import PdfReader

FOLDER = Path(__file__).parent
PDF_PATH = FOLDER / "Shubham_Raj_Resume_Professional.pdf"
MODEL = "openai/gpt-oss-120b"

load_dotenv(FOLDER / ".env")
client = Groq(api_key=os.getenv("GROQ_API_KEY"), max_retries=5)
app = FastAPI()


# ---------- Models ----------
class Experience(BaseModel):
    company: str | None = None
    role: str | None = None
    duration: str | None = None
    description: str | None = None

class Project(BaseModel):
    title: str
    description: str | None = None
    tech_used: list[str] = Field(default_factory=list)

class Resume(BaseModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    github_id: str | None = None
    semester_percentage: str | None = None
    tenth_percentage: str | None = None
    twelfth_percentage: str | None = None
    skills: list[str] = Field(default_factory=list)
    tech_stack: list[str] = Field(default_factory=list)
    experiences: list[Experience] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)

class RecruiterRequest(BaseModel):
    skills: str = Field(examples=["Java, Python, Cloud"])
    tech_stack: str = Field(examples=["Flask, AWS"])

class ChatRequest(BaseModel):
    question: str

class MatchArgs(BaseModel):
    recruiter_skills: list[str]


# ---------- PDF ----------
def read_pdf(file_path: Path) -> str:
    reader = PdfReader(file_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


# ---------- Step 1: parse the resume ----------
def parse_resume(resume_text: str) -> Resume:
    system_prompt = (
        "You are an expert resume parser. Extract information by meaning, not only "
        "by section headings. Include internships in experiences. Do not invent "
        "anything. Use null for a missing value and [] for a missing list. "
        "Return only JSON matching this schema:\n"
        f"{json.dumps(Resume.model_json_schema())}"
    )
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": resume_text}],
    )
    return Resume.model_validate_json(response.choices[0].message.content)

@lru_cache(maxsize=1)  # parse once, reuse for later requests (saves tokens)
def load_resume() -> tuple[str, Resume]:
    text = read_pdf(PDF_PATH)
    return text, parse_resume(text)


# ---------- Step 2: the matching tool ----------
def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+[+#]*(?:\.[a-z0-9]+)*", text.lower())

def match_skills(resume_text: str, recruiter_skills: list[str]) -> dict:
    text = f" {' '.join(tokenize(resume_text))} "
    aliases = {"react": "reactjs", "reactjs": "react", "js": "javascript"}
    matched, missing, seen = [], [], set()
    for skill in recruiter_skills:
        name = " ".join(tokenize(skill))
        if not name or name in seen:
            continue
        seen.add(name)
        found = any(o and f" {o} " in text for o in [name, aliases.get(name)])
        (matched if found else missing).append(skill)
    total = len(matched) + len(missing)
    percentage = round(len(matched) / total * 100, 2) if total else 0.0
    return {"matched": matched, "missing": missing, "percentage": percentage}

def skill_matcher(resume_text: str, recruiter_input: str) -> dict:
    tool = {"type": "function", "function": {
        "name": "match_skills",
        "description": "Match the recruiter's required skills against the resume.",
        "parameters": MatchArgs.model_json_schema(),
    }}
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": "Pull every required skill and tech item "
             "out of the message and call match_skills. Do not calculate yourself."},
            {"role": "user", "content": recruiter_input}],
        tools=[tool],
        tool_choice={"type": "function", "function": {"name": "match_skills"}},
    )
    call = response.choices[0].message.tool_calls[0]
    args = MatchArgs.model_validate_json(call.function.arguments)
    return match_skills(resume_text, args.recruiter_skills)


# ---------- Step 3: answer as text ----------
def ask_llm(system_prompt: str, user_prompt: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}],
    )
    return response.choices[0].message.content


# ---------- Routes ----------
@app.get("/")
def home():
    return FileResponse(FOLDER / "index.html")

@app.post("/analyse")
def analyse(request: RecruiterRequest):
    text, resume = load_resume()
    match = skill_matcher(
        text, f"Skills: {request.skills}\nTech stack: {request.tech_stack}")
    summary = ask_llm(
        "Summarise the candidate for a recruiter using only the data given. "
        "Copy the match percentage exactly. Write short plain text, no markdown.",
        f"Candidate: {resume.model_dump_json()}\nSkill match: {json.dumps(match)}")
    return {"resume": resume, "match": match, "summary": summary}

@app.post("/chat")
def chat(request: ChatRequest):
    _, resume = load_resume()
    answer = ask_llm(
        "You represent this job candidate in an HR interview. Be professional and "
        "answer only from the data below. If the information is not there, say "
        "\"I don't have enough information to answer that.\"\n"
        f"{resume.model_dump_json()}",
        request.question)
    return {"answer": answer}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

