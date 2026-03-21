import numpy as np
import tensorflow as tf
from transformers import BertTokenizerFast

# Labels - same as training
id2label = {0: "OTHER", 1: "NAME", 2: "COMPANY"}

print("Loading tokenizer...")
tokenizer = BertTokenizerFast.from_pretrained("./trained_model")

print("Loading TFLite model...")
interpreter = tf.lite.Interpreter(model_path="assets/ner_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

MAX_LEN = 32

def classify_token(token):
    """Classify a single token as NAME, COMPANY or OTHER"""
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
    confidence = logits[pred_id]
    return id2label[pred_id], confidence

def extract_from_text(text):
    """
    Split text into tokens and classify each one.
    Returns best NAME and COMPANY found.
    """
    # Split by common separators
    import re
    # Split on newlines, pipes, or multiple spaces
    raw_tokens = re.split(r'[\n|]|  +', text.strip())
    raw_tokens = [t.strip() for t in raw_tokens if t.strip()]

    # If no splits found, try single words grouped as chunks
    if len(raw_tokens) == 1:
        words = text.strip().split()
        # Try pairs and triples (names are usually 2-3 words)
        raw_tokens = []
        # Single words
        raw_tokens.extend(words)
        # Word pairs
        for i in range(len(words)-1):
            raw_tokens.append(words[i] + " " + words[i+1])
        # Word triples
        for i in range(len(words)-2):
            raw_tokens.append(words[i] + " " + words[i+1] + " " + words[i+2])

    best_name = ("", 0.0)
    best_company = ("", 0.0)

    for token in raw_tokens:
        if not token.strip():
            continue
        # Skip obvious non-names
        if "@" in token or token.startswith("www") or token.startswith("+") or token.startswith("http"):
            continue
        if any(c.isdigit() for c in token) and len([c for c in token if c.isdigit()]) > 3:
            continue  # skip phone/numbers

        label, confidence = classify_token(token)

        if label == "NAME" and confidence > best_name[1]:
            best_name = (token, confidence)
        elif label == "COMPANY" and confidence > best_company[1]:
            best_company = (token, confidence)

    return {
        "name": best_name[0],
        "company": best_company[0]
    }

# Test
tests = [
    "Yasir Qureshi\nManaging Director\nUnited Threads\nyasir@theunitedthreads.com\n6784517045",
    "Vincent Wukmir\nPresident\n909-949-9779\nvince@flagpin.com",
    "John Smith\nCEO\nGoogle Inc",
    "Sarah Johnson\nMicrosoft Corporation\nsarah@microsoft.com",
    "Arjun Nair\nSenior Software Engineer\nNexGen Technologies\n+91 98456 22311",
    "Priya Menon\nHR Director\nPeopleFirst Consulting\n+91 9345611223",
    "Rahul Sharma\nFounder\nVisionTech Solutions\nrahul@visiontech.com",
    "David Wilson\nSales Manager\nApex Industrial Solutions\ndavid@apexind.com",
]

print("\n=== RESULTS ===")
for text in tests:
    result = extract_from_text(text)
    display = text.replace('\n', ' | ')
    print(f"Input:   {display}")
    print(f"Name:    {result['name']}")
    print(f"Company: {result['company']}")
    print("---")