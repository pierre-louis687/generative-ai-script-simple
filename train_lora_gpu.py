from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling, set_seed
from peft import LoraConfig, get_peft_model, TaskType
import torch, os

set_seed(42)

model_name = "asi/gpt-fr-cased-small"
out_dir = "./lora_adapters_gptfr"

use_cuda = torch.cuda.is_available()
device = "cuda" if use_cuda else "cpu"
print("Device:", device)

tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
model.config.pad_token_id = tok.eos_token_id
model.gradient_checkpointing_enable()
model.config.use_cache = False
model.config.tie_word_embeddings = False

# --- charger corpus et insérer EOS entre paragraphes
with open("mytext/I2P_doc_clean.txt", "r", encoding="utf-8") as f:
    text = f.read().strip()

eos = tok.eos_token
text = text.replace("\n\n", f"\n{eos}\n")  # séparateur clair

# --- tokeniser en un flux
ids = tok(text, return_tensors="pt", truncation=False)["input_ids"][0]

# --- chunking en blocs (GPT2 = 1024 max souvent)
block_size = 1024
chunks = []
for i in range(0, len(ids) - block_size, block_size):
    chunks.append(ids[i:i+block_size])

print("Chunks:", len(chunks), "block_size:", block_size)

class BlockDataset(torch.utils.data.Dataset):
    def __init__(self, blocks):
        self.blocks = blocks
    def __len__(self):
        return len(self.blocks)
    def __getitem__(self, i):
        return {"input_ids": self.blocks[i], "labels": self.blocks[i].clone()}

dataset = BlockDataset(chunks)
data_collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

# --- LoRA (souvent OK sur GPT-2 like : c_attn / c_proj)
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["c_attn", "c_proj"],
    bias="none",
    fan_in_fan_out=True,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

training_args = TrainingArguments(
    output_dir="./results_lora_gptfr",
    num_train_epochs=2,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=5e-5,          # plus safe que 2e-4
    warmup_steps=4,
    weight_decay=0.01,
    fp16=use_cuda,
    logging_steps=25,
    save_steps=200,
    save_total_limit=2,
    report_to="none",
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator,
)

trainer.train()

os.makedirs(out_dir, exist_ok=True)
model.save_pretrained(out_dir)
tok.save_pretrained(out_dir)
print("✅ LoRA sauvegardé dans", out_dir)
