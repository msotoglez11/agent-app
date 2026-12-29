import ast 
import json
import operator
import re
import subprocess
from datetime import datetime

from pathlib import Path

PROJECT=Path(__file__).resolve().parent.parent # my-ai-agent folder
MAX_CHARS=8000



OPERATIONS={
  ast.Add:operator.add,
  ast.Sub: operator.sub, 
  ast.Mult: operator.mul, 
  ast.Div: operator.truediv

}

def calculator(expression):
  def work_out(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
      return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
      return OPERATIONS[type(node.op)](work_out(node.left), work_out(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
      return -work_out(node.operand)
    raise ValueError("only numbers and + - * / ( ) are allowed.")
  return str(work_out(ast.parse(expression, mode="eval").body))

def read_file(path):
  file=(PROJECT/path).resolve()
  if not file.is_relative_to(PROJECT):
    raise ValueError("only files inside the project are allowed.")
  if file.name.startswith(".env"):
    raise ValueError("this file is private")
  if file.stat().st_size>1_000_000:
    raise ValueError("this file is too big to read.")
  
  text=file.read_text()
  if len(text)>MAX_CHARS:
    text=text[:MAX_CHARS]+"\n[The rest was cut because it was too long.]"
  return text

def write_file(path, content):
  file=(PROJECT/path).resolve()
  if not file.is_relative_to(PROJECT):
    raise ValueError("only files inside the project are allowed.")
  if file.name.startswith(".env") or ".git" in file.parts or ".venv" in file.parts:
    raise ValueError("this is protected.")
  if "\n" not in content:
    content=content.replace("\\n", "\n")

  file.parent.mkdir(parents=True, exist_ok=True)
  file.write_text(content)
  return f"Saved {len(content)} characters to {path}"


BLOCKED=["sudo", "rm -rf", "shutdown", "mkfs", "/mnt/c"]

def bash(command):
  for word in BLOCKED:
    if word in command:
      raise ValueError(f"'{word}' is not allowed.")
  
  done=subprocess.run(["bash", "-c", command], cwd=PROJECT, capture_output=True,
                      text=True, timeout=60, stdin=subprocess.DEVNULL)
  output=(done.stdout+done.stderr).strip()
  return output[:MAX_CHARS] or "(no output)"

TODO=[]
MARKS={"pending":"[ ]", "in_progress":"[>]","done":"[x]" }

def todo_write(tasks):
  doing=0
  for t in tasks:
    if t.get("status") not in MARKS:
      return "Error: status  must be pending, in_progress or done."
    if t["status"]=="in_progress":
      doing+=1
  if doing>1:
    return "Error: only one task can be in_progress"
    
  TODO.clear()
  TODO.extend(tasks)
  return "\n".join(f"{MARKS[t['status']]} {t.get('task', '')}" for t in TODO)




FUNCTIONS={"calculator": calculator, "read_file":read_file,"write_file":write_file, "bash": bash,"todo_write":todo_write}
NEEDS_APPROVAL={"bash", "write_file"}

def approved(call):
  if call["name"] not in NEEDS_APPROVAL:
    return True
  print("\nQwen wants to use: ", call["name"])
  for name,value in call["arguments"].items():
    print(f"  {name}: {value}")
  return input("Allow this? (y/n) ").strip().lower()=="y"


def find_tool_calls(answer):
  reply=answer.split("</think>")[-1]
  return re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", reply, re.DOTALL)

def check_approval(call):
  if not approved(call):
    return "Denied: the user said no. Do not try this again."

def write_log(request, result):
  entry={"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "request":request, "result":result[:500]}
  with open(PROJECT/"agent_log.jsonl", "a") as f:
    f.write(json.dumps(entry)+"\n")

BEFORE_TOOL=[check_approval]
AFTER_TOOL=[write_log]

def use_tool(call):
  function=FUNCTIONS[call["name"]]
  for hook in BEFORE_TOOL:
    problem=hook(call)
    if problem:
      return problem
  return function(**call["arguments"])

TAGS=["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
      "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]

def clean(text):
  for tag in TAGS:
    text=text.replace(tag, "< "+tag[1:])
  return text

def run_tool(request):
  try:
    result=use_tool(json.loads(request, strict=False))
  except json.JSONDecodeError:
    result='Error: write the tool call as JSON, like {"name": "read_file", "arguments": {"path": "notes.txt"}}'
  except Exception as error:
    result=f"Error: {type(error).__name__}: {error}"
  
  for hook in AFTER_TOOL:
    hook(request, result)
  return result



TOOLS=[{
  "type": "function",
  "function": {
    "name": "calculator",
    "description": "Work out a math expression. Use it for any calculation.",
    "parameters": {
      "type": "object",
      "properties": {
        "expression": {"type": "string", "description": "For example: 12 * 7"}
      },
      "required": ["expression"]
    }
  }
}, {
  "type": "function",
  "function": {
    "name": "read_file",
    "description": "Read a text file from the project. Use it when the user asks about a file.",
    "parameters": {
      "type": "object",
      "properties": {
        "path": {"type": "string", "description": "For example: Harness/agent.py"}
      },
      "required": ["path"]
    }
  }
},{
  "type": "function",
  "function": {
    "name": "bash",
    "description": "Run a bash command in the project folder. For example to list and search files.",
    "parameters": {
      "type": "object",
      "properties": {
        "command": {"type": "string", "description": "For example: ls Harness"}
      },
      "required": ["command"]
    }
  }
},{
  "type": "function",
  "function": {
    "name": "write_file",
    "description": "Create or save a text file in the project. Use this whenever the user asks to write or save a file. It replaces the file if it exists.",
    "parameters": {
      "type": "object",
      "properties": {
        "path": {"type": "string", "description": "For example: notes/ideas.txt"},
        "content": {"type": "string", "description": "The full text to save"}
      },
      "required": ["path", "content"]
    }
  }

}, {
  "type": "function",
  "function": {
    "name": "todo_write",
    "description": "Save your to-do list. Use it first when a job has 3 or more steps, and again each time you finish a step. Always send the whole list.",
    "parameters": {
      "type": "object",
      "properties": {
        "tasks": {
          "type": "array",
          "items": {
            "type": "object",
            "properties": {
              "task": {"type": "string", "description": "For example: Read soccer.txt"},
              "status": {"type": "string", "enum": ["pending", "in_progress", "done"]}
            },
            "required": ["task", "status"]
          }
        }
      },
      "required": ["tasks"]
    }
  }
}]


def format_tools(tools):
  lines="\n".join(json.dumps(tool) for tool in tools)
  return (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    f"<tools>\n{lines}\n</tools>\n\n"
    "For each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n'
    "</tool_call>"
  )


