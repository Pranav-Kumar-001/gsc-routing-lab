"""
gsc_llm_probe.py — Pretrained Layer Sweep Engine (v1.5)

Key Architectural Fixes:
  1. Multi-Layer Sweep Loop: Automates evaluation across multiple depths 
     (Layers 4, 12, 18, 22) to map out the geometric correlation curve.
  2. Maintained FP32 Stability: Preserves the float32 logit upcasting to prevent nan leaks.
  3. Strict 4-Bit Safety Profile: Fully constrained to operate safely within 4GB VRAM.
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
# Math Engines (Scale-Invariant Framework)
# ============================================================

def phi_exact(h_c, h_s, eps=1e-8):
    hc = F.normalize(h_c, dim=-1, eps=eps)
    hs = F.normalize(h_s, dim=-1, eps=eps)
    return 0.5 * ((hc * hs).sum(dim=-1).mean() + 1.0)


def psi_exact(h_c, h_s, s_c, C, eps=1e-6):
    hc = F.normalize(h_c, dim=-1, eps=eps)
    hs = F.normalize(h_s, dim=-1, eps=eps)
    sc = F.normalize(s_c, dim=-1, eps=eps)

    E_align = (1.0 - (hc * hs).sum(dim=-1)).mean()
    E_retro = (hs - sc).pow(2).mean()  
    E_data  = (hc - sc).pow(2).mean()  
    E_sym   = (C - C.t()).pow(2).mean()

    E_total = E_align + E_retro + E_data + 0.01 * E_sym
    psi = torch.sigmoid(-E_total / (1.0 + E_total.abs()))
    return psi, E_total


def omega_exact(phi, psi, E_total, k=6.0, energy_scale=10.0):
    return torch.sigmoid(k * (psi + phi - 1.0)) * torch.exp(-E_total / energy_scale)


# ============================================================
# Unsupervised Geometric Probe Module
# ============================================================

class GeometricActivationProbe(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.C = nn.Parameter(0.001 * torch.randn(d_model, d_model))
        
    def forward(self, hidden_states):
        x_b = hidden_states.detach()  
        if len(x_b.shape) == 2:
            x_b = x_b.unsqueeze(0)    
        
        h_c = x_b[:, -1, :]
        h_s = x_b[:, -2, :] if x_b.size(1) > 1 else h_c
        s_c = x_b.mean(dim=1)
        
        phi_val = phi_exact(h_c, h_s)
        psi_val, E_geom = psi_exact(h_c, h_s, s_c, self.C)
        omega_val = omega_exact(phi_val, psi_val, E_geom)
        
        return omega_val, E_geom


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
    
    model_id = "Qwen/Qwen2.5-0.5B"
    local_cache_dir = r"E:\hf_cache\transformers"
    d_model = 896
    
    # We will test layers spanning the early, middle, late-middle, and final output zones
    layers_to_sweep = [4, 12, 18, 22] 
    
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
        eval_text = "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer."

    tokens = tokenizer.encode(eval_text, return_tensors="pt").to(device)
    n_tokens = tokens.size(1)
    window_size = 32
    max_tokens_to_test = 200
    
    print(f"Manifold loaded. Processing depth sweep across layers: {layers_to_sweep}")
    sweep_results = {}

    for target_layer in layers_to_sweep:
        print(f"\n>>> Analyzing Layer Depth Block {target_layer}...")
        probe = GeometricActivationProbe(d_model=d_model).to(device)
        
        # Register layer-specific forward activation interceptor hook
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
            
            layer_hidden_states = extracted_activations[0]
            with torch.no_grad():
                omega, _ = probe(layer_hidden_states)
                
            omega_vals.append(omega.item())
            entropy_vals.append(entropy)
            
        # Unhook layer cleanly to clear the computational graph for the next sweep block
        hook_handle.remove()
        
        r_oe = pearson(omega_vals, entropy_vals)
        sweep_results[target_layer] = r_oe
        print(f"  Layer {target_layer} Complete | r(Omega, Entropy) = {r_oe:.4f}")

    print("\n" + "=" * 70)
    print("FINAL STRATIFIED LAYER GEOMETRIC CORRELATION PROFILE")
    print("=" * 70)
    for layer, r_val in sweep_results.items():
        zone = "Early (Syntax)" if layer < 8 else ("Mid (Semantic)" if layer < 16 else "Late (Vocabulary)")
        print(f"Layer {layer:2d} ({zone:16s}) -> r = {r_val:+.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()