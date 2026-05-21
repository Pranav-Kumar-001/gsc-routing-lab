"""
gsc_tinyllama_probe.py — TinyLlama-1.1B Scale-Invariant Layer Sweep

Key Architectural Refactors:
  1. TinyLlama Alignment: Configured for d_model = 2048 and Llama layer structures.
  2. Stratified Layer Sweep: Targets Layers [4, 10, 16, 20] to map early syntax, 
     mid semantics, and deep vocabulary generation zones.
  3. Stable Numerics: Preserves float32 upcasting to prevent large-vocab softmax underflow.
  4. Strict 4-Bit Safety Profile: Engineered to execute fully within 4GB VRAM limits.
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


@torch.no_grad()
def clamp_all_singular_values(C: torch.Tensor, sv_min: float, sv_max: float):
    U, S, Vh = torch.linalg.svd(C, full_matrices=False)
    S_clamped = S.clamp(min=sv_min, max=sv_max)
    C.copy_(U @ torch.diag(S_clamped) @ Vh)


# ============================================================
# Unsupervised Geometric Probe Module
# ============================================================

class GeometricActivationProbe(nn.Module):
    def __init__(self, d_model, sv_min=0.01, sv_max=2.0):
        super().__init__()
        self.sv_min = sv_min
        self.sv_max = sv_max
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
    
    # Target configurations matched directly to your cached TinyLlama asset
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0" 
    local_cache_dir = r"E:\hf_cache\transformers"
    d_model = 2048  # TinyLlama Hidden Size
    
    # TinyLlama has 22 total layers; we sweep across its entire processing depth
    layers_to_sweep = [4, 10, 16, 20] 
    
    print(f"Loading cached {model_id} from {local_cache_dir} in strict 4-bit precision...")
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
    
    # Read text inputs directly from your workspace footprint
    try:
        with open("input.txt", "r", encoding="utf-8") as f:
            eval_text = f.read(5000)  
    except FileNotFoundError:
        eval_text = "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune."

    tokens = tokenizer.encode(eval_text, return_tensors="pt").to(device)
    n_tokens = tokens.size(1)
    window_size = 32
    max_tokens_to_test = 200
    
    print(f"Manifold loaded. Processing depth sweep across layers: {layers_to_sweep}")
    sweep_results = {}

    for target_layer in layers_to_sweep:
        print(f"\n>>> Analyzing Layer Depth Block {target_layer}...")
        probe = GeometricActivationProbe(d_model=d_model).to(device)
        
        extracted_activations = []
        def hook_fn(module, input, output):
            extracted_activations.append(output[0])
            
        # Hook into TinyLlama's structural layer stack
        hook_handle = model.model.layers[target_layer].register_forward_hook(hook_fn)
        
        omega_vals = []
        entropy_vals = []
        
        for idx in range(window_size, min(n_tokens, window_size + max_tokens_to_test)):
            ctx = tokens[:, idx - window_size : idx]
            extracted_activations.clear()
            
            with torch.no_grad():
                outputs = model(ctx)
                
            # Upcast to float32 to prevent FP16 numerical underflow on TinyLlama's vocab space
            probs = F.softmax(outputs.logits[0, -1, :].float(), dim=-1)
            entropy = -(probs * (probs + 1e-10).log()).sum().item()
            
            layer_hidden_states = extracted_activations[0]
            with torch.no_grad():
                omega, _ = probe(layer_hidden_states)
                
            omega_vals.append(omega.item())
            entropy_vals.append(entropy)
            
        hook_handle.remove()
        
        r_oe = pearson(omega_vals, entropy_vals)
        sweep_results[target_layer] = r_oe
        print(f"  Layer {target_layer} Complete | r(Omega, Entropy) = {r_oe:.4f}")

    print("\n" + "=" * 70)
    print("TINYLLAMA STRATIFIED LAYER GEOMETRIC CORRELATION PROFILE")
    print("=" * 70)
    for layer, r_val in sweep_results.items():
        zone = "Early (Syntax)" if layer < 6 else ("Mid (Semantic)" if layer < 14 else "Late (Vocabulary)")
        print(f"Layer {layer:2d} ({zone:16s}) -> r = {r_val:+.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()