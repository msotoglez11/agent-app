from qwen3.model import load_qwen, generate, format_messages

from Harness.tools import TOOLS, format_tools, find_tool_calls, run_tool

def agent_loop(model, tokenizer, messages, max_steps=5):
    for step in range(max_steps):
        print("Qwen3: ", end="")
        answer=generate(model, tokenizer, format_messages(messages, think=True), max_new_tokens=1000)
        reply=answer.split("</think>")[-1].strip()
        messages.append({"role": "assistant", "content":reply})

        tool_calls=find_tool_calls(answer)
        if not tool_calls:
            return 
        
        results=""

        for request in tool_calls:
            result=run_tool(request)
            print(f"[tool] {request} -> {result[:200]}")
            results+=f"<tool_response>\n{result}\n</tool_response>\n"
        messages.append({"role":"user", "content":results.strip()})
    print("Stopped. too many steps")

def  chat_loop(model, tokenizer):
    system="You are a helpful assistant. Reply in the same language the user writes in. Always use the calculator for math, never work it out yourself."
    messages=[{"role":"system", "content":system+"\n\n"+format_tools(TOOLS)}]

    print("Ask something, or 'quit' to stop.")

    while True:
        question=input("You: ").strip()

        if question.lower() in ("", "quit"):
            break
        messages.append({"role": "user", "content": question})
        agent_loop(model, tokenizer, messages)
        print("-"*40)

if __name__=="__main__":
  qwen, tokenizer=load_qwen()
  chat_loop(qwen, tokenizer)