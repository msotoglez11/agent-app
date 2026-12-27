from qwen3.model import load_qwen, generate, format_messages

from Harness.tools import TOOLS, format_tools

def  chat_loop(model, tokenizer):
    system="You are a helpful assistant. Reply in the same language the user writes in."
    messages=[{"role":"system", "content":system+"\n\n"+format_tools(TOOLS)}]

    print("Ask something, or 'quit' to stop.")

    while True:
        question=input("You: ").strip()

        if question.lower() in ("", "quit"):
            break
        messages.append({"role": "user", "content": question})

        print("Qwen3: ", end="")

        answer=generate(model, tokenizer, format_messages(messages, think=True), max_new_tokens=1000)

        reply=answer.split("<|think>")[-1].strip()
        messages.append({"role": "assistant", "content": reply})
        print("-"*40)

if __name__=="__main__":
  qwen, tokenizer=load_qwen()
  chat_loop(qwen, tokenizer)