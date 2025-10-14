# src/train_model.py
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration, AdamW
from preprocessing import preprocess_dataset

class StudentHelpdeskDataset(Dataset):
    def __init__(self, inputs, targets):
        self.input_ids = inputs["input_ids"]
        self.attention_mask = inputs["attention_mask"]
        self.labels = targets["input_ids"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx]
        }

def train(csv_path, epochs=3, batch_size=8, learning_rate=5e-5, model_name="t5-small"):
    # Preprocess data
    inputs, targets, tokenizer = preprocess_dataset(csv_path, tokenizer_name=model_name)
    dataset = StudentHelpdeskDataset(inputs, targets)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = T5ForConditionalGeneration.from_pretrained(model_name).to(device)

    optimizer = AdamW(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(loader):.4f}")

    # Save model
    model.save_pretrained("models/student_helpdesk_t5")
    tokenizer.save_pretrained("models/student_helpdesk_t5")
    print("✅ Model trained and saved successfully.")

if __name__ == "__main__":
    train(csv_path="../data/student_helpdesk_dataset.csv")
