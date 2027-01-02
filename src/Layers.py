import json 

import torch
from torch import nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file 


device = "cuda" if torch.cuda.is_available() else "cpu"

class TinyQwen(torch.nn.Module):
  def __init__(self,vocab_size: int = 151936, hidden_shape: int = 1024):
    super().__init__()
    self.embedded_tokens = nn.Embedding(vocab_size,hidden_shape)
  
  def forward(self,input_ids: torch.Tensor) -> torch.Tensor:
    x = self.embedded_tokens(input_ids)
    return x


class RMSNorm(torch.nn.Module):
  def __init__(self, size: int, epds: float = 1e-6):
    super().__init__()
    self.weights = nn.Parameter(torch.ones(size))
    self.epds = epds
  
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # Calculate mean square over the final dimension (-1) and keep dimensions for broadcasting
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + self.epds) * self.weights


class Attention(torch.nn.Module):
  def __init__(self,input_shape: int =1024,hidden_shape: int = 1024,output_shape: int = 2048):
    super().__init__()
    self.input_shape = input_shape
    self.hidden_shape = hidden_shape
    self.output_shape = output_shape
    self.q_proj = nn.Linear(input_shape,hidden_shape, bias=False)
    self.k_proj = nn.Linear(input_shape,hidden_shape, bias=False)
    self.v_proj = nn.Linear(input_shape,hidden_shape, bias=False)

  def forward(self,x: torch.Tensor, q_head: int = 16, kv_head: int = 8) -> torch.Tensor:

    # I expect x to be of shape (B, T, 1024)
    B, T, _ = x.shape
  
    q = self.q_proj(x).view(B,T,q_head,128).transpose(1,2)
    k = self.k_proj(x).view(B,T,kv_head,128).transpose(1,2)
    v = self.v_proj(x).view(B,T,kv_head,128).transpose(1,2)

    return q,k,v



class QKNorm(torch.nn.Module):
  def __init__(self):
    pass
  def forward(self, x:torch.Tensor) -> torch.Tensor:
    return x
