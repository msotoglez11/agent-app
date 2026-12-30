from fastapi import FastAPI

from Harness.agent import agent_loop, new_chat 
from qwen3.model import load_qwen

app=FastAPI()
qwen, tokenizer=load_qwen("4B-8bit")
messages=new_chat()

