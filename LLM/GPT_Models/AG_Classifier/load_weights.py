import torch
from transformers import GPT2LMHeadModel as HF_GPT2LMHeadModel

@torch.no_grad()
def load_pretrained_weights(custom_model, hf_model_name="openai-community/gpt2"):
    print(f"Loading pretrained weights from: {hf_model_name}...")
    hf_model = HF_GPT2LMHeadModel.from_pretrained(hf_model_name)

    hf_sd=hf_model.state_dict()
    custom_sd=custom_model.state_dict()

    for key in hf_sd.keys():
        # Skip the original 50,257 language model head; we use our 4-class classifier
        if "lm_head" in key:
            continue

        if key in custom_sd:
            if key.endswith("c_attn.weight") or key.endswith("c_fc.weight") or key.endswith("c_proj.weight"):
                custom_sd[key].copy_(hf_sd[key].t())
            else:
                custom_sd[key].copy_(hf_sd[key])

    print("Pretrained weights loaded successfully!")
    return custom_model