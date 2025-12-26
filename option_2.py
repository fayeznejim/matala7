import os
import math
from collections import Counter
import pandas as pd


BASE_DIR = "asr_phoneme_assignment"
os.makedirs(BASE_DIR, exist_ok=True)

docs = {
    # 2 clean text files
    "doc_text_1.txt": "green apple juice",
    "doc_text_2.txt": "sweet green apple",

    # 2 ASR-like files (errors on query words)
    "doc_asr_1.txt": "grain ample jews",          # green->grain, apple->ample, juice->jews
    "doc_asr_2.txt": "sweet green ample juice",   # apple->ample only
}

for fn, content in docs.items():
    with open(os.path.join(BASE_DIR, fn), "w", encoding="utf-8") as f:
        f.write(content + "\n")

# Query (NO errors)
QUERY = "green apple juice"


PH = {
    "green": ["G", "R", "IY", "N"],
    "apple": ["AE", "P", "AH", "L"],
    "juice": ["JH", "UW", "S"],
    "sweet": ["S", "W", "IY", "T"],

    # ASR error words
    "grain": ["G", "R", "EY", "N"],
    "ample": ["AE", "M", "P", "AH", "L"],
    "jews":  ["JH", "UW", "Z"],
}


def text_to_phonemes(text: str) -> list[str]:
    """
    Convert whitespace tokenized text to a phoneme sequence.
    Adds '#' boundary markers between words and at the end.
    """
    phonemes = []
    for w in text.lower().split():
        if w not in PH:
            raise ValueError(f"Word '{w}' not in toy phoneme dictionary PH.")
        phonemes.extend(["#"] + PH[w])
    phonemes.append("#")
    return phonemes

def phoneme_3grams(phonemes: list[str]) -> list[tuple[str, str, str]]:
    return [tuple(phonemes[i:i+3]) for i in range(len(phonemes) - 2)]

def vectorize_3grams(text: str) -> Counter:
    phs = text_to_phonemes(text)
    grams = phoneme_3grams(phs)
    return Counter(grams)

def cosine(a: Counter, b: Counter) -> float:
    dot = 0.0
    for k, av in a.items():
        dot += av * b.get(k, 0)

    na = math.sqrt(sum(v*v for v in a.values()))
    nb = math.sqrt(sum(v*v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


q_ph = text_to_phonemes(QUERY)
q_grams = phoneme_3grams(q_ph)
q_vec = Counter(q_grams)

print("QUERY:", QUERY)
print("Query phonemes:", q_ph)
print("Query phoneme-3grams:", q_grams)
print()


rows = []
for fn in sorted(docs.keys()):
    path = os.path.join(BASE_DIR, fn)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()

    d_vec = vectorize_3grams(text)
    score = cosine(q_vec, d_vec)

    rows.append({
        "document": fn,
        "text": text,
        "cosine_similarity": score,
        "unique_3grams": len(d_vec),
        "total_3grams": sum(d_vec.values()),
    })

df = pd.DataFrame(rows).sort_values("cosine_similarity", ascending=False)
df["cosine_similarity"] = df["cosine_similarity"].round(4)


print(df.to_string(index=False))

out_csv = os.path.join(BASE_DIR, "results.csv")
df.to_csv(out_csv, index=False, encoding="utf-8")
print(f"\nSaved results to: {out_csv}")
print(f"Files are in folder: {BASE_DIR}")
