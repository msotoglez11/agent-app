from qwen3.model import load_qwen, generate, format_messages, TOOL_CALL_TOKEN
from Harness.tools import TOOLS, TODO, format_tools, find_tool_calls, run_tool, clean




def agent_loop(model, tokenizer, messages, max_steps=15):
    first=len(messages)
    last_request=None
    stuck=False
    TODO.clear()
    rounds=0
    for step in range(max_steps):
        print("Qwen3: ", end="")
        answer=generate(model, tokenizer, format_messages(messages, think=True), max_new_tokens=3000, blocked=TOOL_CALL_TOKEN if stuck else None)
        messages.append({"role": "assistant", "content": answer.strip()})

        tool_calls=find_tool_calls(answer)
        if not tool_calls:
            break
        
        results=""

        for request in tool_calls:
            if request==last_request:
                result="You just ran this call. The result is above. Use it to answer the user now."
                stuck=True
            else:
                result=run_tool(request)
                stuck=False
            last_request=request
            print(f"[tool] {request} -> {result[:200]}")
            results+=f"<tool_response>\n{clean(result)}\n</tool_response>\n"
        
        rounds+=1
        if any('"name:": "todo_write"' in request for request in tool_calls):
            rounds=0
        unfinished=any(t["status"]!="done" for t in TODO)

        if unfinished and rounds>=2:
            results+="Reminder: your to-do list is out of date. Call todo_write now with the whole list."
            rounds=0
            print("[reminder sent]")
        
        messages.append({"role":"user", "content":results.strip()})

    else: 
        print("Stopped: too many steps.")
        
    for m in messages[first:]:
        if m["role"]=="assistant":
            m["content"]=m["content"].split("</think>")[-1].strip()


def new_chat():
    system=("You are a helpful assistant. Reply in the same language the user writes in. "
        "Always use the calculator for math, never work it out yourself. Never say you used a tool unless you called it. Even for easy sums, call the calculator. "
        "Tools are only for math, files, commands and your to-do-list. You can summarize, explain and write text yourself, without a tool. "
        "For a job with three or more steps, write a to-do list first and update it after each step. "
        "Read each file once. Do every step the user asked for, then answer.")
    return [{"role":"system", "content":system+"\n\n"+format_tools(TOOLS)}]
    

def  chat_loop(model, tokenizer):
    messages=new_chat()

    print("Ask something, or 'quit' to stop.")

    while True:
        question=input("You: ").strip()

        if question.lower() in ("", "quit"):
            break
        messages.append({"role": "user", "content": question})
        agent_loop(model, tokenizer, messages)
        print("-"*40)

if __name__=="__main__":
  qwen, tokenizer=load_qwen("4B-8bit")
  chat_loop(qwen, tokenizer)