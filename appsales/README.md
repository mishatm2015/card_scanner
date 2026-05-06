# Business Card NER Model Integration

This folder contains the integration for the Business Card NER (Named Entity Recognition) model.

## Model Files Required

Place the following files in the `appsales/assets/` directory:

- `model_float16.tflite` (127 MB) - The trained NER model
- `vocab.txt` (227 KB) - BERT tokenizer vocabulary

## Model Details

### Architecture
- **Type**: BERT-based token classification model
- **Input**: Business card text (up to 128 tokens)
- **Output**: BIO-tagged entities (Name, Company, Email, Phone)

### Model Inputs
1. **input_ids**: `int32 [1, 128]` - Token IDs from vocab.txt
2. **attention_mask**: `int32 [1, 128]` - 1 for real tokens, 0 for padding

### Model Output
- **logits**: `float32 [1, 128, 9]` - Label scores for each token position

### Label Mapping
```
0 = O          (Other/Outside entity)
1 = B-PER      (Begin Person name)
2 = I-PER      (Inside Person name)
3 = B-ORG      (Begin Organization)
4 = I-ORG      (Inside Organization)
5 = B-EMAIL    (Begin Email)
6 = I-EMAIL    (Inside Email)
7 = B-PHONE    (Begin Phone)
8 = I-PHONE    (Inside Phone)
```

## How It Works

1. **Tokenization**: Text is tokenized using BERT WordPiece tokenizer
   - Special tokens: `[CLS]` at start, `[SEP]` at end
   - Unknown tokens mapped to `[UNK]` (ID 100)
   - Padding with `[PAD]` (ID 0) to reach 128 tokens

2. **Inference**: Model processes all tokens at once
   - Returns logits for each token position
   - Argmax applied to get predicted label per token

3. **Entity Extraction**: BIO tags are decoded
   - Consecutive tokens with same entity type are joined
   - Results: name, company, email, phone

## Flutter Integration

The model is integrated in `lib/services/card_ner_service.dart`:

```dart
// Initialize the service
final service = CardNerService();
await service.initialize();

// Extract entities from card text
final result = await service.extract(cardText);

// Access results
print(result.name);      // Person name
print(result.company);   // Organization name
print(result.email);     // Email address
print(result.phone);     // Phone number
```

## Testing the Model (Python)

Create a test script to verify the model works:

```python
import numpy as np
import tflite_runtime.interpreter as tflite

# Load vocabulary
with open("assets/vocab.txt", encoding="utf-8") as f:
    vocab = {line.strip(): i for i, line in enumerate(f)}

# Load model
interpreter = tflite.Interpreter(model_path="assets/model_float16.tflite")
interpreter.allocate_tensors()

# Test with sample text
card_text = "John Smith CEO TechCorp john@techcorp.com +1-555-0123"
# ... (tokenization and inference code)
```

## Advantages Over Previous Approach

1. **Better Context**: 128 tokens vs 32 - sees entire card at once
2. **Proper NER**: Industry-standard BIO tagging scheme
3. **Higher Accuracy**: Full BERT model for better entity recognition
4. **Simpler Pipeline**: Single pass, no chunk generation/selection
5. **Multi-word Entities**: Properly handles "John Michael Smith"

## Model Size Consideration

- Model size: 127 MB
- Ensure sufficient device storage and memory
- Consider quantization if size is a concern

## Troubleshooting

If the model fails to load:
1. Check that `model_float16.tflite` exists in `appsales/assets/`
2. Check that `vocab.txt` exists in `appsales/assets/`
3. Verify file sizes (model should be ~127 MB)
4. Check Flutter logs for detailed error messages
5. Ensure `pubspec.yaml` lists both assets correctly
