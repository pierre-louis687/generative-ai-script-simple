from langdetect import detect, LangDetectException
import re

# 1. Charger le corpus
print("Chargement du corpus")
input_path = "mytext/I2P_doc.txt"
output_path = "mytext/I2P_doc_clean.txt"

with open(input_path, 'r', encoding='utf-8') as f:
    text = f.read()

# 2. Nettoyer le texte brut
def nettoyer_texte(texte):
    print("Nettoyage du texte")

    # 1) Normaliser apostrophe typographique
    texte = texte.replace("’", "'")

    # 2) Espaces
    texte = re.sub(r"\s+", " ", texte)

    # 3) Numéros de page uniquement (pas tous les nombres)
    texte = re.sub(r"\[\d+\]|\bPage\s+\d+\b", "", texte)

    # 4) Garder lettres/chiffres Unicode + ponctuation utile + apostrophe
    texte = re.sub(r"[^\w\s.,;:!?'\-]", "", texte, flags=re.UNICODE)

    # 5) Espaces avant ponctuation
    texte = re.sub(r"\s+([,.!?;:])", r"\1", texte)

    return texte.strip()

test = "J’ai aimé l’amour qu’elle m’a donné. Stéphanie n’est plus là."
print(nettoyer_texte(test))

text_clean = nettoyer_texte(text)

# 3. Découper en phrases (en filtrant les phrases vides/courtes)
sentences = [s.strip() for s in re.split(r'[.!?]', text_clean) if len(s.strip()) > 10]

# 4. Filtrer le français et détecter l'anglais
fr_sentences = []
english_sentences = []

for s in sentences:
    try:
        lang = detect(s)
        if lang == 'fr':
            fr_sentences.append(s)
        elif lang == 'en':
            english_sentences.append(s)
    except LangDetectException:
        continue  # Ignorer les phrases indétectables

# 5. Afficher un rapport
print(f"=== RAPPORT DE NETTOYAGE ===")
print(f"Phrases totales analysées : {len(sentences)}")
print(f"Phrases en français conservées : {len(fr_sentences)}")
print(f"Phrases en anglais supprimées : {len(english_sentences)}")
print(f"Taux de conservation : {len(fr_sentences)/len(sentences)*100:.1f}%")

if english_sentences:
    print("\nExemples de phrases en anglais supprimées :")
    for i, s in enumerate(english_sentences[:5], 1):
        print(f"{i}. {s}")

# 6. Sauvegarder le corpus nettoyé
clean_text = '. '.join(fr_sentences)

with open(output_path, 'w', encoding='utf-8') as f:
    f.write(clean_text)

print(f"\nCorpus nettoyé sauvegardé dans : {output_path}")
print(f"Taille du corpus nettoyé : {len(clean_text.split())} mots")