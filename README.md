# TinyQwen (qwen3-from-scratch)

Qwen3-0.6B written from scratch in PyTorch, to understand how LLM inference works.

The goal is to load the official pretrained weights into hand-written layers, generate text with a KV cache, and check the outputs against Hugging Face `transformers`.

> **Status:** work in progress. A ticked box below means that step is done and tested.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch transformers safetensors huggingface_hub pytest
```

`transformers` is used for the tokenizer and as the reference in tests. The model code does not use it.

## Layout

```
model.py      layers and the full model
loader.py     download and load weights
generate.py   generation loop
tests/        comparisons against Hugging Face
```

## Model facts

Confirm these against the downloaded `config.json`.

| Setting | Value |
|---|---|
| Layers | 28 |
| Hidden size | 1024 |
| Query heads / KV heads | 16 / 8 |
| Head size | 128 |
| Feed-forward size | 3072 |
| Vocabulary | 151,936 |
| RoPE theta | 1,000,000 |
| RMSNorm epsilon | 1e-6 |
| Bias in linear layers | none |
| Output layer | tied to the embedding |

## Implementation steps

### 1. Look at the files
- [ ] Download with `huggingface_hub.snapshot_download("Qwen/Qwen3-0.6B")`
- [ ] Read `config.json`
- [ ] Print every tensor name and shape in `model.safetensors`

**Done when:** you can say what each tensor in one layer is for.

### 2. RMSNorm
- [ ] `x / sqrt(mean(x^2) + eps) * weight`, over the last dimension
- [ ] Compute in float32

**Done when:** it matches the reference `input_layernorm` of layer 0.

### 3. Feed-forward (SwiGLU)
- [ ] `down_proj(silu(gate_proj(x)) * up_proj(x))`

**Done when:** it matches the reference `mlp` of layer 0.

### 4. RoPE
- [ ] Build cos and sin for a given list of positions
- [ ] Rotate queries and keys, not values
- [ ] Pair the first half of each head with the second half (`rotate_half`), not neighbouring elements

**Done when:** it matches the reference rotation on random input.

### 5. Attention
- [ ] Shapes: `q_proj` 1024 to 2048; `k_proj`, `v_proj` 1024 to 1024; `o_proj` 2048 to 1024
- [ ] Apply `q_norm` and `k_norm` to each head, **before** RoPE
- [ ] Repeat each KV head twice, next to each other (`repeat_interleave`)
- [ ] Scale by `1 / sqrt(128)`, apply the causal mask, softmax in float32

**Done when:** layer 0 attention matches the reference.

### 6. Full model
- [ ] Block: `x = x + attn(norm1(x))`, then `x = x + mlp(norm2(x))`
- [ ] Embedding, 28 blocks, final norm, output layer
- [ ] Reuse the embedding weights for the output layer
- [ ] Load with `load_state_dict(..., strict=True)`, handling the `model.` prefix and the tied weight

**Done when:** your logits match the reference.

### 7. Generation
- [ ] Greedy decoding first
- [ ] Stop on the end token IDs in `generation_config.json`
- [ ] Use the tokenizer's chat template for chat prompts

**Done when:** you get the same first 50 greedy tokens as the reference.

### 8. KV cache
- [ ] Store keys and values for each layer
- [ ] Prefill the whole prompt, then feed one token at a time
- [ ] Offset RoPE positions by the cache length
- [ ] Check the mask when feeding more than one token with a non-empty cache

**Done when:** output is identical with and without the cache, and the cached version is faster.

### 9. Measure
- [ ] Temperature and top-p sampling
- [ ] Record tokens per second and time to first token
- [ ] Add your results to this README

## Checking against Hugging Face

```python
ref = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B", dtype=torch.float32
).eval()

with torch.no_grad():
    expected = ref(ids).logits
    actual = my_model(ids)

print((expected - actual).abs().max())
assert torch.allclose(expected, actual, atol=1e-3)
```

When something differs, use `register_forward_hook` to compare layer by layer and find the first mismatch.

## Roadmap

- [ ] Continuous batching
- [ ] Streaming HTTP API
- [ ] Paged KV cache
- [ ] CUDA attention kernel
