import torch 
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from tokenizers import Tokenizer
from qwen3.quant import QuantLinear


END_TOKEN=151645
TOOL_CALL_TOKEN=151657

QWEN3_CONFIG={
  "vocab_size": 151936,
    "context_length": 40960,
    "emb_dim": 1024,
    "n_heads": 16,
    "n_layers": 28,
    "hidden_dim": 3072,       # feed forward size
    "head_dim": 128,          # size of each head
    "n_kv_groups": 8,         # shared key/value sets
    "rope_base": 1000000.0
}
QWEN3_17B_CONFIG={**QWEN3_CONFIG, "emb_dim": 2048, "hidden_dim": 6144}

QWEN3_4B_CONFIG={**QWEN3_CONFIG, "emb_dim": 2560, "hidden_dim":9728, "n_layers":36, "n_heads": 32, "rope_base":5000000.0, "quant":True}

MODELS={
  "0.6B": ("Qwen/Qwen3-0.6B", ["model.safetensors"], QWEN3_CONFIG),
  "1.7B": ("Qwen/Qwen3-1.7B",
           ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
           QWEN3_17B_CONFIG),
  "1.7B-8bit":("Qwen/Qwen3-1.7B",
            ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
            {**QWEN3_17B_CONFIG, "quant": True}), 
  "4B-8bit": ("Qwen/Qwen3-4B-Instruct-2507",
            ["model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors"],
            QWEN3_4B_CONFIG)
}
#----- The parts -------

def linear(cfg, d_in, d_out):
  if cfg.get("quant"):
    return QuantLinear(d_in, d_out)
  return nn.Linear(d_in, d_out, bias=False) 

class RMSNorm(nn.Module):
  def __init__(self,emb_dim, eps=1e-6):
    super().__init__()

    self.eps=eps
    self.scale=nn.Parameter(torch.ones(emb_dim))
  def forward(self,x):
    mean_sq=(x**2).mean(dim=-1, keepdim=True)

    return self.scale*x/torch.sqrt(mean_sq+self.eps)

class FeedForward(nn.Module):
  def __init__(self,cfg):
    super().__init__()

    self.fc1=linear(cfg, cfg["emb_dim"], cfg["hidden_dim"])
    self.fc2=linear(cfg, cfg["emb_dim"], cfg["hidden_dim"])
    self.fc3=linear(cfg, cfg["hidden_dim"], cfg["emb_dim"])

  def forward(self,x):
    gate=nn.functional.silu(self.fc1(x))
    content=self.fc2(x)
    return self.fc3(gate*content)

def compute_rope(head_dim, base, context_length):
  speeds=1.0/(base**(torch.arange(0, head_dim, 2).float()/head_dim))

  positions=torch.arange(context_length).float()

  angles=positions[:,None]*speeds[None,:]
  angles=torch.cat([angles,angles], dim=1)

  return torch.cos(angles), torch.sin(angles)

def apply_rope(x,cos,sin,start=0):
  num_tokens=x.shape[2]
  half=x.shape[-1]//2

  a=x[...,:half]
  b=x[...,half:]

  cos=cos[start:start+num_tokens]
  sin=sin[start:start+num_tokens]

  swapped=torch.cat([-b,a], dim=-1)

  return (x*cos +swapped*sin).to(x.dtype)

class GroupedQueryAttention(nn.Module):
  def __init__(self,cfg):
    super().__init__()

    self.n_heads=cfg["n_heads"]
    self.n_kv_groups=cfg["n_kv_groups"]
    self.head_dim=cfg["head_dim"]
    self.group_size=self.n_heads//self.n_kv_groups

    self.W_query=linear(cfg, cfg["emb_dim"], self.n_heads*self.head_dim)
    self.W_key=linear(cfg,cfg["emb_dim"], self.n_kv_groups*self.head_dim)

    self.W_value=linear(cfg, cfg["emb_dim"], self.n_kv_groups*self.head_dim)
    self.out_proj=linear(cfg, self.n_heads*self.head_dim, cfg["emb_dim"])

    self.q_norm=RMSNorm(self.head_dim)
    self.k_norm=RMSNorm(self.head_dim)
  def forward(self,x,cos,sin,cache=None):
    b, num_tokens, _=x.shape

    #split into heads
    queries=self.W_query(x).view(b,num_tokens,self.n_heads, self.head_dim).transpose(1,2)
    keys=self.W_key(x).view(b,num_tokens, self.n_kv_groups, self.head_dim).transpose(1,2)

    values=self.W_value(x).view(b,num_tokens, self.n_kv_groups, self.head_dim).transpose(1,2)

    #how many tokens already saved?

    start=0 if cache is None else cache[0].shape[2]

    queries=apply_rope(self.q_norm(queries), cos, sin,start=start)
    keys=apply_rope(self.k_norm(keys), cos, sin, start=start)

    #put saved ones in front of the new ones

    if cache is not None:
      keys=torch.cat([cache[0], keys], dim=2)
      values=torch.cat([cache[1], values], dim=2)
    new_cache=(keys, values)

    keys=keys.repeat_interleave(self.group_size, dim=1)
    values=values.repeat_interleave(self.group_size, dim=1)
    scores=queries @ keys.transpose(2,3)

    #new tokens can see all the saved ones
    mask=torch.triu(torch.ones(num_tokens, start+num_tokens, dtype=torch.bool, 
    device=x.device), diagonal=1+start)
    scores=scores.masked_fill(mask, float("-inf"))
    weights=torch.softmax(scores/self.head_dim**0.5, dim=-1)

    context=(weights@values).transpose(1,2).reshape(b,num_tokens,-1)

    return self.out_proj(context), new_cache


  #-----The model---------

class TransformerBlock(nn.Module):
  def __init__(self,cfg):
    super().__init__()
    self.att=GroupedQueryAttention(cfg)
    self.ff=FeedForward(cfg)
    self.norm1=RMSNorm(cfg["emb_dim"])
    self.norm2=RMSNorm(cfg["emb_dim"])

  def forward(self,x,cos,sin,cache=None):
    shortcut=x
    x=self.norm1(x)
    x, new_cache=self.att(x,cos,sin,cache)
    x=shortcut+x
    shortcut=x
    x=self.norm2(x)
    x=self.ff(x)
    x=shortcut+x

    return x, new_cache

class Qwen3Model(nn.Module):
  def __init__(self,cfg):
    super().__init__()

    self.tok_emb=nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
    self.trf_blocks=nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
    self.final_norm=RMSNorm(cfg["emb_dim"])
    self.out_head=nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
    self.out_head.weight=self.tok_emb.weight

    cos, sin=compute_rope(cfg["head_dim"], cfg["rope_base"], cfg["context_length"])
    self.register_buffer("cos",cos, persistent=False)
    self.register_buffer("sin", sin, persistent=False)

  def forward(self, in_idx, cache=None):
    x=self.tok_emb(in_idx)

    new_cache=[]
    for i, block in enumerate(self.trf_blocks):
      block_cache=None if cache is None else cache[i]
      x, updated=block(x, self.cos, self.sin, block_cache)
      new_cache.append(updated)
    x=self.final_norm(x)
    return self.out_head(x[:, -1:]), new_cache

#-----Load the weights-----

def weight_names(model):
  names={"tok_emb.weight": "model.embed_tokens.weight",
         "out_head.weight": "model.embed_tokens.weight",
         "final_norm.scale":"model.norm.weight" }
  for i in range(len(model.trf_blocks)):
    mine=f"trf_blocks.{i}."
    qwen=f"model.layers.{i}."
    names[mine+"att.W_query.weight"]=qwen+"self_attn.q_proj.weight"
    names[mine+"att.W_key.weight"]=qwen+"self_attn.k_proj.weight"
    names[mine+"att.W_value.weight"]=qwen+"self_attn.v_proj.weight"
    names[mine+"att.out_proj.weight"]=qwen+"self_attn.o_proj.weight"
    names[mine+"att.q_norm.scale"]=qwen+"self_attn.q_norm.weight"
    names[mine+"att.k_norm.scale"]=qwen+"self_attn.k_norm.weight"
    names[mine+"ff.fc1.weight"]=qwen+"mlp.gate_proj.weight"   # the gate
    names[mine+"ff.fc2.weight"]=qwen+"mlp.up_proj.weight"     # the content
    names[mine+"ff.fc3.weight"]=qwen+"mlp.down_proj.weight"
    names[mine+"norm1.scale"]=qwen+"input_layernorm.weight"
    names[mine+"norm2.scale"]=qwen+"post_attention_layernorm.weight"

  return names

def load_weights(model,paths):
  wanted={}
  for mine, theirs in weight_names(model).items():
    wanted.setdefault(theirs, []).append(mine)
  
  for path in paths:
    with safe_open(path,framework="pt") as f:
      for theirs in f.keys():
        for mine in wanted.pop(theirs, []):
          layer_name, part=mine.rsplit(".",1)
          layer=model.get_submodule(layer_name)
          if isinstance(layer,QuantLinear):
            layer.load(f.get_tensor(theirs).to(layer.scale.device))
          else:
            getattr(layer,part).data.copy_(f.get_tensor(theirs))
  if wanted:
    raise ValueError(f"weights  not found: {list(wanted)[:3]}")

def load_qwen(size="1.7B", device=None):
  """Build the model, load Qwen's weights, and return the model and its tokenizer"""
  repo, files, cfg=MODELS[size]
  if device is None:
    device="cuda" if torch.cuda.is_available() else "cpu"
  
  paths=[hf_hub_download(repo, file) for file in files]
  tokenizer=Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json")).compile()

  torch.set_default_dtype(torch.bfloat16)
  with torch.device(device):
    model=Qwen3Model(cfg)
  torch.set_default_dtype(torch.float32)

  load_weights(model, paths)
  model=model.to(device)
  model.eval()

  return model, tokenizer



#------ Chatting--------

def format_chat(question, think=False):
  text=f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
  if not think:
    text+="<think>\n\n</think>\n\n"
  return text

def format_messages(messages, think=False):
  text=""
  for m in messages:
    text+=f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
  text+="<|im_start|>assistant\n"
  if not think:
    text+="<think>\n\n</think>\n\n"
  return text
def generate(model,tokenizer, prompt, max_new_tokens=300, temperature=0.7, top_k=20, blocked=None):
  device=next(model.parameters()).device
  ids=torch.tensor([tokenizer.encode(prompt).ids]).to(device)

  answer=[]
  printed=""
  with torch.no_grad():
    logits, cache=model(ids)
    for _ in range(max_new_tokens):
      scores=logits[:,-1]

      if blocked is not None:
        scores[:, blocked]= float("-inf")

      if temperature>0:
        top_values, _=torch.topk(scores, top_k)
        scores=scores.masked_fill(scores<top_values[:,[-1]], float("-inf"))
        probs=torch.softmax(scores/temperature, dim=1)
        next_id=torch.multinomial(probs, num_samples=1)
      else:
        next_id=scores.argmax(dim=-1, keepdim=True)

      if next_id.item()==END_TOKEN:
        break
      
      answer.append(next_id.item())

      
      text=tokenizer.decode(answer)
      if not text.endswith("\ufffd"):
        print(text[len(printed):], end="", flush=True)
        printed=text

      logits, cache=model(next_id, cache)
    print()

    return tokenizer.decode(answer)

def ask(model, tokenizer, question, max_new_tokens=300, think=False):
  return generate(model, tokenizer, format_chat(question, think), max_new_tokens)

if __name__=="__main__":
  qwen, tokenizer=load_qwen()
  print("Running on: ", next(qwen.parameters()).device)
  ask(qwen, tokenizer, "What is the capital of France")
    