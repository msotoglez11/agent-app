import sys
import time
import torch
from qwen3.model import load_qwen, generate, format_chat

size=sys.argv[1]
qwen, tokenizer=load_qwen(size)
print(f"{size}: {torch.cuda.memory_allocated()/1e9:.2f} GB on the GPU")

for q in ["What is the capital of France?",
          "Explain what a computer is in two sentences.",
          "A train leaves at 14:20 and arrives at 17:05. How long is the trip?"]:
  print("\nQ:", q)
  begin=time.time()
  answer=generate(qwen, tokenizer, format_chat(q, think="4B" in size), temperature=0)
  tokens=len(tokenizer.encode(answer).ids)
  print(f"[{tokens/(time.time()-begin):.0f} tokens per second]")