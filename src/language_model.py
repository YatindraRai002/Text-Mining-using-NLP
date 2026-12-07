from collections import Counter, defaultdict
import re, random

def train_ngram_model(documents, n=3):
    tokens = []
    for doc in documents:
        words = re.findall(r"[a-z']+", str(doc).lower())
        tokens.extend(["<s>"] * (n-1) + words + ["</s>"])
    counts = Counter()
    context_counts = Counter()
    for i in range(n-1, len(tokens)):
        context = tuple(tokens[i-n+1:i]) if n > 1 else tuple()
        target = tokens[i]
        counts[(context, target)] += 1
        context_counts[context] += 1
    vocab = set(tokens)
    return {"n": n, "counts": counts, "context_counts": context_counts, "vocab": vocab}

def predict_next_words(model, prefix, top_k=10):
    n = model["n"]
    words = re.findall(r"[a-z']+", prefix.lower())
    context = tuple((["<s>"] * max(0,n-1-len(words)) + words)[-(n-1):]) if n > 1 else tuple()
    denom = model["context_counts"].get(context, 0)
    candidates = []
    for (ctx, word), count in model["counts"].items():
        if ctx == context:
            # Add-one smoothing.
            prob = (count + 1) / (denom + max(1, len(model["vocab"])))
            candidates.append((word, prob))
    return sorted(candidates, key=lambda x: x[1], reverse=True)[:top_k]

def generate_text(model, prefix, max_words=25):
    output = prefix.strip()
    current = output
    for _ in range(max_words):
        choices = predict_next_words(model, current, 1)
        if not choices: break
        nxt = choices[0][0]
        if nxt == "</s>": break
        output += " " + nxt
        current = output
    return output
