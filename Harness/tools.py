import ast 
import json
import operator
import re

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

FUNCTIONS={"calculator": calculator, "read_file":read_file}


def find_tool_calls(answer):
  reply=answer.split("</think>")[-1]
  return re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", reply, re.DOTALL)

def run_tool(request):
  try:
    call=json.loads(request)
    function=FUNCTIONS[call["name"]]
    return function(**call["arguments"])
  except Exception as error:
    return f"Error: {type(error).__name__}: {error}"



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
  
print(run_tool('{"name": "read_file", "arguments": {"path": "Harness/agent.py"}}')[:100])
print(run_tool('{"name": "read_file", "arguments": {"path": "../../../etc/passwd"}}'))