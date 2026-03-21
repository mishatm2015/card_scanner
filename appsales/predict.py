import numpy as np
import tensorflow as tf
from transformers import BertTokenizerFast
import re

id2label = {0: "OTHER", 1: "NAME", 2: "COMPANY"}

tokenizer = BertTokenizerFast.from_pretrained("./trained_model")
interpreter = tf.lite.Interpreter(model_path="assets/ner_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

MAX_LEN = 32

def classify_token(token):
    encoded = tokenizer(
        str(token).strip(),
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="np"
    )
    input_ids = encoded["input_ids"].astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], input_ids)
    interpreter.invoke()
    logits = interpreter.get_tensor(output_details[0]['index'])[0]
    pred_id = np.argmax(logits)
    confidence = float(logits[pred_id])
    return id2label[pred_id], confidence

def is_junk(token):
    """Skip tokens that are clearly not names or companies"""
    token = token.strip()
    if not token:
        return True
    if "@" in token:
        return True
    if token.lower().startswith("www"):
        return True
    if token.startswith("http"):
        return True
    # Skip if mostly digits (phone numbers)
    digit_count = len([c for c in token if c.isdigit()])
    if digit_count > 3:
        return True
    # Skip single characters
    if len(token) <= 1:
        return True
    return False

def extract(text):
    # Step 1: Split text into chunks
    # Try newline split first
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    # If all on one line, split by common separators
    if len(lines) == 1:
        lines = re.split(r'[|,]', text)
        lines = [l.strip() for l in lines if l.strip()]

    # If still one chunk, split into individual words
    if len(lines) == 1:
        words = text.strip().split()
        lines = words  # classify word by word

    # Step 2: Classify every chunk and collect all results
    all_results = []
    for chunk in lines:
        if is_junk(chunk):
            continue
        label, conf = classify_token(chunk)
        all_results.append((chunk, label, conf))

    # Step 3: For single-word-line mode, also try 2-word and 3-word combinations
    # but ONLY from consecutive words
    words = text.strip().split()
    if len(lines) == len(words):  # we split into individual words
        # Try pairs
        for i in range(len(words) - 1):
            combo = words[i] + " " + words[i+1]
            if not is_junk(combo):
                label, conf = classify_token(combo)
                all_results.append((combo, label, conf))
        # Try triples
        for i in range(len(words) - 2):
            combo = words[i] + " " + words[i+1] + " " + words[i+2]
            if not is_junk(combo):
                label, conf = classify_token(combo)
                all_results.append((combo, label, conf))
        # Try 4-word combinations for long company names
        for i in range(len(words) - 3):
            combo = words[i] + " " + words[i+1] + " " + words[i+2] + " " + words[i+3]
            if not is_junk(combo):
                label, conf = classify_token(combo)
                all_results.append((combo, label, conf))

    # Step 4: Pick best NAME and COMPANY
    # Filter by minimum confidence threshold
    THRESHOLD = 0.7

    name_candidates = [(t, c) for t, l, c in all_results if l == "NAME" and c >= THRESHOLD]
    company_candidates = [(t, c) for t, l, c in all_results if l == "COMPANY" and c >= THRESHOLD]

    # Sort by confidence
    name_candidates.sort(key=lambda x: x[1], reverse=True)
    company_candidates.sort(key=lambda x: x[1], reverse=True)

    # Pick best — prefer longer matches (more complete names)
    best_name = ""
    best_company = ""

    if name_candidates:
        # Among top confidence names, prefer the longer one
        top_conf = name_candidates[0][1]
        top_names = [(t, c) for t, c in name_candidates if c >= top_conf - 0.1]
        best_name = max(top_names, key=lambda x: len(x[0]))[0]

    if company_candidates:
        top_conf = company_candidates[0][1]
        top_companies = [(t, c) for t, c in company_candidates if c >= top_conf - 0.1]
        best_company = max(top_companies, key=lambda x: len(x[0]))[0]

    # Step 5: Make sure name and company don't overlap
    if best_name and best_company:
        name_words = set(best_name.lower().split())
        company_words = set(best_company.lower().split())
        overlap = name_words & company_words
        if overlap:
            # Keep whichever has higher confidence
            name_conf = next((c for t, c in name_candidates if t == best_name), 0)
            comp_conf = next((c for t, c in company_candidates if t == best_company), 0)
            if name_conf >= comp_conf:
                best_company = ""
            else:
                best_name = ""

    return best_name, best_company

# ---- MAIN LOOP ----
print("\n============================")
print("  Business Card Extractor")
print("============================")
print("Tip: For best results, paste text with each field on a new line.")
print("Type 'quit' to exit.\n")

while True:
    print("Enter text (press ENTER twice when done):")
    lines = []
    while True:
        line = input()
        if line.lower() == "quit":
            print("Goodbye!")
            exit()
        if line == "" and lines:
            break
        lines.append(line)

    text = "\n".join(lines)
    name, company = extract(text)

    print("\n----- RESULT -----")
    print(f"Name:    {name if name else 'Not found'}")
    print(f"Company: {company if company else 'Not found'}")
    print("------------------\n")