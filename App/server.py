from starlette.middleware.trustedhost import TrustedHostMiddleware
from threading import Lock 
from pathlib import Path 
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from Harness.agent import agent_loop, new_chat 
from qwen3.model import load_qwen

app=FastAPI()
qwen, tokenizer=load_qwen("4B-8bit")
messages=new_chat()
work=Lock()

# only two addresses page can have 
ALLOWED={"http://127.0.0.1:8000", "http://localhost:8000"}

#refuses requests that use any other name for this server
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

#runs before every request
@app.middleware("http")
async def guard(request, call_next):
    origin=request.headers.get("origin")
    if origin is not None and origin not in ALLOWED:
        return JSONResponse({"detail": "not allowed"}, status_code=403)
    return await call_next(request)


Page=Path(__file__).parent/"page"
app.mount("/page", StaticFiles(directory=Page))
@app.get("/")
def home():
    return FileResponse(Page/"index.html")

class Question(BaseModel):
    text: str=Field(min_length=1, max_length=8000)

@app.post("/chat")
def chat(question: Question):
    #try to take the key, without waiting for it
    if not work.acquire(blocking=False):
        raise HTTPException(409, "busy")
    try:

        messages.append({"role":"user", "content":question.text})
        agent_loop(qwen, tokenizer,messages)
        return {"answer": messages[-1]["content"]}
    finally:
        work.release()


#gives the page the chat so far
@app.get("/history")
def history():
    shown=[] # only what user should see
    for m in messages:
        text=m["content"]
        # skip system prompt
        if m["role"]=="system" or "<tool_call>" in text or text.startswith("<tool_response>"):
            continue
        #"user"  becomes "you", everything else is agent

        shown.append({"who": "you" if m["role"]=="user" else "agent", "text": text})
    return shown #fastapi turns list into json

#Start new empty chat

@app.post("/new")
def new():
    if not work.acquire(blocking=False):
        raise HTTPException(409, "busy")
    try:

        messages[:]=new_chat()
        return {"ok": True}
    finally:
        work.release()