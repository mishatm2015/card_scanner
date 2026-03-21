import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizerFast, BertForTokenClassification
from torch.optim import AdamW
import pandas as pd
from sklearn.model_selection import train_test_split

# Labels
LABELS = ["OTHER", "NAME", "COMPANY", "PHONE", "EMAIL", "ADDRESS"]
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for i, l in enumerate(LABELS)}

print("Loading dataset...")
df = pd.read_csv("business_card.csv")
df = df.dropna()

# Group tokens into sentences (every 10 tokens = one card)
sentences, sentence_labels = [], []
tokens, tags = [], []
for _, row in df.iterrows():
    tokens.append(str(row["token"]))
    tags.append(label2id.get(row["label"], 0))
    if len(tokens) == 10:
        sentences.append(tokens)
        sentence_labels.append(tags)
        tokens, tags = [], []

print(f"Total samples: {len(sentences)}")

# Tokenizer
tokenizer = BertTokenizerFast.from_pretrained("huawei-noah/TinyBERT_General_4L_312D")

class NERDataset(Dataset):
    def __init__(self, sentences, labels):
        self.sentences = sentences
        self.labels = labels

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        tokens = self.sentences[idx]
        labels = self.labels[idx]
        encoding = tokenizer(
            tokens,
            is_split_into_words=True,
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt"
        )
        word_ids = encoding.word_ids()
        aligned_labels = []
        for word_id in word_ids:
            if word_id is None:
                aligned_labels.append(-100)
            else:
                aligned_labels.append(labels[word_id])

        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(aligned_labels)
        }

# Split data
train_s, val_s, train_l, val_l = train_test_split(
    sentences, sentence_labels, test_size=0.1, random_state=42
)

train_dataset = NERDataset(train_s, train_l)
val_dataset = NERDataset(val_s, val_l)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)

print("Loading TinyBERT model...")
model = BertForTokenClassification.from_pretrained(
    "huawei-noah/TinyBERT_General_4L_312D",
    num_labels=len(LABELS),
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True
)

optimizer = AdamW(model.parameters(), lr=5e-5)
device = torch.device("cpu")
model.to(device)

# Training
print("Training started...")
for epoch in range(3):
    model.train()
    total_loss = 0
    for i, batch in enumerate(train_loader):
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if i % 50 == 0:
            print(f"Epoch {epoch+1} | Batch {i}/{len(train_loader)} | Loss: {loss.item():.4f}")

    print(f"✅ Epoch {epoch+1} done | Avg Loss: {total_loss/len(train_loader):.4f}")

# Save model
print("Saving model...")
model.save_pretrained("./trained_model")
tokenizer.save_pretrained("./trained_model")
print("✅ Model saved to ./trained_model")