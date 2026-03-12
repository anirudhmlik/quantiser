import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
from bitnet.bitlinear import BitLinear

def should_quantize(name):
    """
    Determine if this module should be quantized.
    We target specific projection layers of Falcon.
    """
    target_names = [
        "query_key_value",
        "dense",
        "dense_h_to_4h",
        "dense_4h_to_h"
    ]
    for target in target_names:
        if target in name:
            return True
            
    # Do not quantize embeddings or lm_head
    return False


def replace_linear_with_bitlinear(model):
    """Recursively replaces nn.Linear with BitLinear based on the should_quantize rule."""
    
    for name, module in list(model.named_children()): # Convert to list to avoid runtime errors on modified iterators
        if isinstance(module, nn.Linear):
            full_name = f"{name}.weight" # To construct a full name if we needed
            if should_quantize(name):
                # Replace it
                bit_linear = BitLinear.from_linear(module)
                setattr(model, name, bit_linear)
                print(f"Replaced {name} with BitLinear")
            else:
                pass
        else:
            # Recursively apply to children
            replace_linear_with_bitlinear(module)

    return model

if __name__ == "__main__":
    model_id = "./models/falcon-rw-1b-original"
    print(f"Loading {model_id}...")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.float16
    )
    
    print("Replacing linear layers with BitLinear...")
    model = replace_linear_with_bitlinear(model)
    
    # Check that it worked
    print("\nModel structure after conversion:")
    print([(name, type(mod)) for name, mod in model.named_modules() if isinstance(mod, BitLinear)])
    
    save_dir = "./models/falcon-rw-1b-bitlinear"
    print(f"\nSaving model to {save_dir}...")
    model.save_pretrained(save_dir, safe_serialization=True)
    print("Done!")
