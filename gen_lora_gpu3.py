import os
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import warnings
from transformers import logging

warnings.filterwarnings("ignore")
logging.set_verbosity_error()

base = "asi/gpt-fr-cased-small"
adapters = "./lora_adapters_gptfr"

tokenizer = AutoTokenizer.from_pretrained(base, use_fast=False)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(base)
model = PeftModel.from_pretrained(model, adapters)
model.eval().to("cuda" if torch.cuda.is_available() else "cpu")


#prompt = "Théorie de l'évolution des systèmes d'information"
prompt="est-ce que I2P fournit de l’anonymat suffisant"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        top_k=50,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

text = tokenizer.decode(out[0], skip_special_tokens=True)

# Terminer proprement sur un point
if "." in text:
    text = text[: text.rfind(".") + 1]

print(text)

#Votre niveau d’anonymat peut être décrit  comme une honte et une honte pour le système. Le système est une institution, un ensemble de règles, qui font partie intégrante de la vie sociale. Les gens se sentent obligés de porter des vêtements qui ne les rendent pas invisibles, comme ce sont eux qui les portent et ils veulent qu'on les voit à travers leurs yeux. Ces derniers, par leur attitude envers le système, sont perçus comme des ennemis potentiels du système. Ils n'ont jamais été en mesure de répondre aux questions sur le système mais ils ont toujours eu l'impression que le système était différent.
