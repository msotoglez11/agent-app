import ast 
import json
import operator
import re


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

FUNCTIONS={"calculator": calculator}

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
  
if __name__=="__main__":
  print(run_tool('{"name": "calculator", "arguments": {"expression": "4897*293"}}'))
  print(run_tool('{"name": "calculator", "arguments": {"expression": "17*36-45"}}'))
  print(run_tool('{"name": "calculator", "arguments": {"expression": "__import__(\'os\').listdir()"}}'))