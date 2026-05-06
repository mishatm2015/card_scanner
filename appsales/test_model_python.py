"""
Test script for the Business Card NER Model
Based on the integration guide from the model provider
"""

import numpy as np

# Load vocabulary
print("Loading vocabulary...")
with open("assets/vocab.txt", encoding="utf-8") as f:
    vocab = {line.strip(): i for i, line in enumerate(f)}

UNK_ID = vocab.get("[UNK]", 100)
CLS_ID = vocab.get("[CLS]", 101)
SEP_ID = vocab.get("[SEP]", 102)
PAD_ID = vocab.get("[PAD]", 0)
MAX_LEN = 128

LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG",
          "B-EMAIL", "I-EMAIL", "B-PHONE", "I-PHONE"]

print(f"Vocabulary size: {len(vocab)}")


def tokenize_word(word):
    """Simple WordPiece tokenizer"""
    word = word.lower()
    if word in vocab:
        return [word]
    
    tokens = []
    start = 0
    while start < len(word):
        end = len(word)
        found = None
        while start < end:
            substr = word[start:end]
            candidate = substr if start == 0 else "##" + substr
            if candidate in vocab:
                found = candidate
                break
            end -= 1
        if found is None:
            return [word]  # fallback: treat as UNK
        tokens.append(found)
        start = end
    return tokens


def encode(text):
    """Encode text to model inputs"""
    words = text.split()
    tokens = ["[CLS]"]
    word_to_token = []
    
    for word in words:
        sub = tokenize_word(word)
        word_to_token.append(len(tokens))  # first subtoken index
        tokens.extend(sub)
    
    tokens.append("[SEP]")
    
    ids = [vocab.get(t, UNK_ID) for t in tokens]
    mask = [1] * len(ids)
    
    # Pad to MAX_LEN
    ids += [PAD_ID] * (MAX_LEN - len(ids))
    mask += [0] * (MAX_LEN - len(mask))
    
    return (np.array([ids[:MAX_LEN]], dtype=np.int32),
            np.array([mask[:MAX_LEN]], dtype=np.int32),
            words, word_to_token)


# Load TFLite model
print("Loading model...")
try:
    import tflite_runtime.interpreter as tflite
    Interpreter = tflite.Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter

interpreter = Interpreter(model_path="assets/model_float16.tflite")
interpreter.allocate_tensors()

inp = interpreter.get_input_details()
outp = interpreter.get_output_details()

print(f"Input 0: {inp[0]['name']} - shape {inp[0]['shape']}")
print(f"Input 1: {inp[1]['name']} - shape {inp[1]['shape']}")
print(f"Output: {outp[0]['name']} - shape {outp[0]['shape']}")


def predict(card_text):
    """Run inference on business card text"""
    input_ids, attention_mask, words, word_to_token = encode(card_text)
    
    interpreter.set_tensor(inp[0]['index'], input_ids)
    interpreter.set_tensor(inp[1]['index'], attention_mask)
    interpreter.invoke()
    
    logits = interpreter.get_tensor(outp[0]['index'])[0]  # shape [128, 9]
    
    result = {"name": [], "company": [], "email": [], "phone": []}
    
    for word_idx, token_pos in enumerate(word_to_token):
        if token_pos >= MAX_LEN:
            break
        label_id = int(np.argmax(logits[token_pos]))
        label = LABELS[label_id]
        word = words[word_idx]
        
        if "PER" in label:
            result["name"].append(word)
        if "ORG" in label:
            result["company"].append(word)
        if "EMAIL" in label:
            result["email"].append(word)
        if "PHONE" in label:
            result["phone"].append(word)
    
    return {k: " ".join(v) if v else "Not found" for k, v in result.items()}


# Interactive test loop
print("\n=== Business Card NER (TFLite) ===")
print("Paste card text, press Enter twice. Type 'quit' to exit.\n")

while True:
    print("Enter card text:")
    lines = []
    while True:
        line = input()
        if line.lower() == "quit":
            exit()
        if line == "" and lines:
            break
        lines.append(line)
    
    out = predict(" ".join(lines))
    print("\n-------- RESULT --------")
    for k, v in out.items():
        print(f"{k.capitalize():8}: {v}")
    print("------------------------\n")
