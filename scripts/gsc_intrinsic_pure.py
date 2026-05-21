"""
gsc_intrinsic_pure.py — Zero-Parameter Pure Geometric Topography Sweep (v1.1)

Key Architectural Fixes:
  1. Dimensionality Guard: Restores collapsed batch dimensions from quantized layers 
     directly inside the pure calculator block [T, D] -> [1, T, D].
  2. Maintained Scale Invariance & Precision: Retains unit normalization and float32 
     upcasting to protect against scale drift or logit underflow.
"""

import os
import math
import time

# Force Hugging Face to use your local E: drive folder structure
os.environ["HF_HOME"] = r"E:\hf_cache\transformers"

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ============================================================
# Pure Intrinsic Geometry Engines (Zero Parameters)
# ============================================================

def calculate_pure_geometry(x_b, eps=1e-6):
    """Calculates the raw, unweighted structural alignment vectors directly."""
    # FIXED: Dimensionality guard to handle squeezed batch shapes from quantized inferences [T, D] -> [1, T, D]
    if len(x_b.shape) == 2:
        x_b = x_b.unsqueeze(0)

    # Enforce strict scale invariance across the activation vectors
    hc = F.normalize(x_b[:, -1, :], dim=-1, eps=eps)
    hs = F.normalize(x_b[:, -2, :], dim=-1, eps=eps) if x_b.size(1) > 1 else hc
    sc = F.normalize(x_b.mean(dim=1), dim=-1, eps=eps)

    # Core geometric structural invariants
    phi = 0.5 * ((hc * hs).sum(dim=-1).mean() + 1.0)
    E_align = (1.0 - (hc * hs).sum(dim=-1)).mean()
    E_retro = (hs - sc).pow(2).mean()
    E_data  = (hc - sc).pow(2).mean()

    E_total = E_align + E_retro + E_data
    psi = torch.sigmoid(-E_total / (1.0 + E_total.abs()))
    
    # Unweighted valence score engine calculation
    omega = torch.sigmoid(6.0 * (psi + phi - 1.0)) * torch.exp(-E_total / 10.0)
    return omega.item()


def pearson(a, b):
    a = torch.tensor(a, dtype=torch.float32)
    b = torch.tensor(b, dtype=torch.float32)
    a, b = a - a.mean(), b - b.mean()
    return (a @ b / (a.norm() * b.norm()).clamp(min=1e-8)).item()


# ============================================================
# Main Execution Pipeline
# ============================================================

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    local_cache_dir = r"E:\hf_cache\transformers"
    
    # Map every structural depth zone of the network
    layers_to_sweep = [4, 10, 16, 20]
    
    print(f"Loading cached {model_id} from {local_cache_dir} in 4-bit precision...")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4"
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=local_cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        quantization_config=quant_config, 
        device_map="auto",
        cache_dir=local_cache_dir
    )
    model.eval()
    
    try:
        with open("input.txt", "r", encoding="utf-8") as f:
            eval_text = f.read(5000)
    except FileNotFoundError:
        eval_text = "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune."

    tokens = tokenizer.encode(eval_text, return_tensors="pt").to(device)
    n_tokens = tokens.size(1)
    window_size = 32
    max_tokens_to_test = 200
    
    print(f"Sequence tokenized. Running zero-parameter sweep across layers: {layers_to_sweep}")
    sweep_results = {}

    for target_layer in layers_to_sweep:
        extracted_activations = []
        def hook_fn(module, input, output):
            extracted_activations.append(output[0])
            
        hook_handle = model.model.layers[target_layer].register_forward_hook(hook_fn)
        
        omega_vals = []
        entropy_vals = []
        
        for idx in range(window_size, min(n_tokens, window_size + max_tokens_to_test)):
            ctx = tokens[:, idx - window_size : idx]
            extracted_activations.clear()
            
            with torch.no_grad():
                outputs = model(ctx)
                
            probs = F.softmax(outputs.logits[0, -1, :].float(), dim=-1)
            entropy = -(probs * (probs + 1e-10).log()).sum().item()
            
            # Isolate the raw hidden layer state activations directly
            layer_hidden_states = extracted_activations[0].detach()
            
            omega_pure = calculate_pure_geometry(layer_hidden_states)
            omega_vals.append(omega_pure)
            entropy_vals.append(entropy)
            
        hook_handle.remove()
        
        r_oe = pearson(omega_vals, entropy_vals)
        sweep_results[target_layer] = r_oe
        print(f"  Layer {target_layer:2d} Complete | Pure r = {r_oe:+.4f}")

    print("\n" + "=" * 70)
    print("PURE ZERO-PARAMETER INTROSPECTIVE CORRELATION MAP")
    print("=" * 70)
    for layer, r_val in sweep_results.items():
        zone = "Early (Syntax)" if layer < 6 else ("Mid (Semantic)" if layer < 14 else "Late (Vocabulary)")
        print(f"Layer {layer:2d} ({zone:16s}) -> Pure Intrinsic r = {r_val:+.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()