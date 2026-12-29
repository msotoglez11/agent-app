import torch
import torch.nn as nn

def quantize(weight):
    biggest=weight.abs().amax(dim=1, keepdim=True)
    scale=biggest/127
    small=torch.round(weight/scale).to(torch.int8)
    return small,scale

class QuantLinear(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.register_buffer("small", torch.zeros(d_out, d_in, dtype=torch.int8))
        self.register_buffer("scale", torch.ones(d_out, 1, dtype=torch.float32))

    def load(self,weight):
        small, scale= quantize(weight.float())
        self.small.copy_(small)
        self.scale.copy_(scale)

    def forward(self,x):
        out=nn.functional.linear(x, self.small.to(x.dtype))
        return (out*self.scale.squeeze(1)).to(x.dtype)

if __name__=="__main__":
    normal=nn.Linear(1024, 3072, bias=False)
    quant=QuantLinear(1024, 3072)
    quant.load(normal.weight.data)

    x=torch.randn(2, 5, 1024)
    a=normal(x)
    b=quant(x)
    print(b.shape)
    print(f"off by {((a-b).abs().mean()/a.abs().mean()*100).item():.2f}%")