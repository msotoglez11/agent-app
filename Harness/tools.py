import json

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
  