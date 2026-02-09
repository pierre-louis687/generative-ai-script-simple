# generative-ai-script-simple

TRAINING AND GENERATIVE TOOLS 

This code is free to use and modify.

Demo is at https://www.carburantpascher.org/text-api/


- train_lora_gpu.py
  This script is the training script. It uses "asi/gpt-fr-cased-small" model from huggingface. The model language is french. It is configured for CUDA and GPU, but you can use it with a CPU. It uses torch and transformers.
  The script is training on a corpus text which must be clean as shown in the mytext folder.

- gen-lora-gpu3.py 
  This script is the text générator once the training has been done. A prompt is in the code, you can change it with your own.

- nettoyer_texte.py
  This script is used to clean a raw text.

- Requirements.txt
  This file is used to install all python dependencies for the project.
  
  - Create first a virtual env : Python3 -m venv ~/myvenv

  - Activate the virtual environment: source ~/myvenv/bin/activate (for bash)

  - Install the requirements : pip install -r requirements.txt

  - Run the training : python train_lora_gpu.py

  - Run the text generator : python gen-lora-gpu3.py 


USE YOUR OWN CORPUS

You can replace the corpus in the mytext folder with your own text and clean it with nettoyer_texte.py. 
But you must train it with the "asi/gpt-fr-cased-small" model before genrate some sentences. 
It is possible to use another model (in english for example or another language) like "inspectorsolaris/gpt2_french" or "flaubert/flaubert_small_cased" or anyone you want, but some parameters in the script must be changed according to the model documentation.

It is possible to use the genrator on your web site.
Have a look at https://www.carburantpascher.org/text-api/