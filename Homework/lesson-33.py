import torch
import json
from transformers import AutoTokenizer

MODEL_NAME="gpt2"
DATA_PATH = "/Users/mac/Desktop/Machine Learning/DL/Homework/instruction-data.json"

## Tokenizer
tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME)

# GPT-2 does not have a padding token by default,
# so we use the EOS token as the padding token.
tokenizer.pad_token = tokenizer.eos_token

print("Tokenizer loaded successfully")
print("Pad token:", tokenizer.pad_token)
print("Pad token ID:", tokenizer.pad_token_id)


### Load instruction JSON
with open(DATA_PATH, "r", encoding="utf-8") as f:
    data=json.load(f)
    
print("Number of examples:", len(data))
print("\nFirst example:")

print(data[0])

### Convert each instruction into text and tokenize it
tokenized_data=[]

for example in data:
    instruction=example["instruction"]
    input_text=example.get("input", "")
    output=example["output"]
    
    if input_text.strip():
        prompt = (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            f"### Response:\n"
        )
    else:
        prompt=(
            f"### Instruction:\n{instruction}\n\n"
            f"### Response:\n"
        )
        
    full_text=prompt+output+tokenizer.eos_token
    
    # Tokenize promt separately so we know which tokens to mask 
    prompt_tokens=tokenizer(
        prompt,
        add_special_tokens=False
    )
    
    full_tokens=tokenizer(
        full_text,
        add_special_tokens=False
    )

    tokenized_data.append({
        "input_ids": full_tokens["input_ids"],
        "attention_mask": full_tokens["attention_mask"],
        "prompt_length": len(prompt_tokens["input_ids"])
    })
 


print("Tokenization complete.")
print("First tokenized example:")
print(tokenized_data[0])   
        
        
        
class CustomDataCollator:
    def __init__(self, tokenizer):
        self.tokenizer=tokenizer
        self.pad_token_id=tokenizer.pad_token_id
        
    
    def __call__(self, examples):
        # Find the maximum sequence length in this batch
        max_length=max(
            len(example["input_ids"])
            for example in examples
        )
        
        batch_input_ids=[]
        batch_attention_mask=[]
        batch_labels=[]
        
        for example in examples:
            input_ids=example["input_ids"]
            attention_mask=example["attention_mask"]
            prompt_length = example["prompt_length"]
            
            # Calculate how much padding is needed
            padding_lenght=max_length-len(input_ids)
            
            # Dynamic padding
            padded_input_ids=input_ids+[self.pad_token_id]* padding_lenght
            padded_attention_mask=attention_mask+[0]* padding_lenght
            
            # Create labels from input_ids
            labels=input_ids.copy()
            
            # Mask user prompt tokens
            labels[:prompt_length] = [-100] * prompt_length
            
            # Mask padding tokens
            labels = labels + [-100] * padding_lenght
            
            batch_input_ids.append(padded_input_ids)
            batch_attention_mask.append(padded_attention_mask)
            batch_labels.append(labels)
            
        
        # Convert lists into PyTorch tensors
        batch={
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }   
        
        return batch

    

## Test the Collator
collator=CustomDataCollator(tokenizer)


batch=collator(tokenized_data[:4])

print("Batch created successfully!\n")

for key, value in batch.items():
    print(f"{key}:")
    print("Shape:", value.shape)
    print(value)


