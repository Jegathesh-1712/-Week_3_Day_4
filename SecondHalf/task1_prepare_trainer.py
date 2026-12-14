
import inspect
import numpy as np
from collections import Counter

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, f1_score

print("\n========== TASK 1: PREPARE DATA AND TRAINER ==========")

# 1. Load dataset (2000 rows)
dataset = load_dataset("dair-ai/emotion", split="train[:2000]")

print("\nOriginal Dataset Size:", len(dataset))
print("Original Label Distribution:", Counter(dataset["label"]))

# 2. Split training and validation data
split_data = dataset.train_test_split(
    test_size=0.2,
    seed=42,
    stratify_by_column="label"
)

train_data = split_data["train"]
val_data = split_data["test"]

print("\nTraining Size:", len(train_data))
print("Validation Size:", len(val_data))

print("\nTraining Label Distribution:",
      Counter(train_data["label"]))
print("Validation Label Distribution:",
      Counter(val_data["label"]))

# 3. Load DistilBERT tokenizer
model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

# 4. Tokenization function
def tokenize(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding=False
    )

train_data = train_data.map(tokenize, batched=True)
val_data = val_data.map(tokenize, batched=True)

print("\nTokenization Completed!")

# 5. Load classification model
num_labels = dataset.features["label"].num_classes

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=num_labels
)

print("\nModel Loaded Successfully!")
print("Number of Labels:", num_labels)

# 6. Data collator
data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

# 7. Evaluation metrics
def compute_metrics(eval_pred):
    predictions, labels = eval_pred

    predictions = np.argmax(predictions, axis=1)

    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="weighted")

    return {
        "accuracy": accuracy,
        "f1": f1
    }

# 8. Training arguments
training_params = {
    "output_dir": "./results",
    "learning_rate": 2e-5,
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 16,
    "num_train_epochs": 2,
    "save_strategy": "no",
    "report_to": "none"
}

# Support different Transformers versions
if "eval_strategy" in inspect.signature(
    TrainingArguments.__init__
).parameters:
    training_params["eval_strategy"] = "epoch"
else:
    training_params["evaluation_strategy"] = "epoch"

training_args = TrainingArguments(**training_params)

# 9. Create Trainer
trainer_params = {
    "model": model,
    "args": training_args,
    "train_dataset": train_data,
    "eval_dataset": val_data,
    "data_collator": data_collator,
    "compute_metrics": compute_metrics
}

if "processing_class" in inspect.signature(
    Trainer.__init__
).parameters:
    trainer_params["processing_class"] = tokenizer
else:
    trainer_params["tokenizer"] = tokenizer

trainer = Trainer(**trainer_params)

print("\nTrainer Created Successfully!")
print("Learning Rate: 2e-5")
print("Epochs: 2")
print("Batch Size: 16")
print("Evaluation: Every Epoch")

print("\n========== TASK 1 COMPLETED ==========")
print("Ready for fine-tuning in Task 2!")
