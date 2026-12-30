from pathlib import Path 
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI
from pydantic import BaseModel, Field

from Harness.agent import agent_loop, new_chat 
from qwen3.model import load_qwen

app=FastAPI()
qwen, tokenizer=load_qwen("4B-8bit")
messages=new_chat()

Page=Path(__file__).parent/"page"
app.mount("/page", StaticFiles(directory=Page))
@app.get("/")
def home():
    return FileResponse(Page/"index.html")

class Question(BaseModel):
    text: str=Field(min_length=1, max_length=8000)

@app.post("/chat")
def chat(question: Question):
    messages.append({"role":"user", "content":question.text})
    agent_loop(qwen, tokenizer,messages)
    return {"answer": messages[-1]["content"]}

