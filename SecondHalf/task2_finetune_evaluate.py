
import time
import inspect
import numpy as np

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    pipeline
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

print("\n========== TASK 2: FINE-TUNE AND EVALUATE ==========")

# 1. Load the same dataset and split
dataset = load_dataset("dair-ai/emotion", split="train[:2000]")

split_data = dataset.train_test_split(
    test_size=0.2,
    seed=42,
    stratify_by_column="label"
)

train_data = split_data["train"]
val_data = split_data["test"]

X_train = train_data["text"]
X_val = val_data["text"]

y_train = train_data["label"]
y_val = val_data["label"]

num_labels = dataset.features["label"].num_classes
label_names = dataset.features["label"].names

print("\nTraining Samples:", len(train_data))
print("Validation Samples:", len(val_data))
print("Labels:", label_names)

# 2. Load tokenizer and model
model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=num_labels,
    id2label={i: name for i, name in enumerate(label_names)},
    label2id={name: i for i, name in enumerate(label_names)}
)

# 3. Tokenization
def tokenize(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding=False
    )

train_data = train_data.map(tokenize, batched=True)
val_data = val_data.map(tokenize, batched=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# 4. Evaluation metrics
def compute_metrics(eval_pred):
    predictions, labels = eval_pred

    predictions = np.argmax(predictions, axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="weighted")
    }

# 5. Training arguments
training_params = {
    "output_dir": "./task2_results",
    "learning_rate": 2e-5,
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 16,
    "num_train_epochs": 2,
    "logging_strategy": "epoch",
    "save_strategy": "no",
    "report_to": "none"
}

if "eval_strategy" in inspect.signature(
    TrainingArguments.__init__
).parameters:
    training_params["eval_strategy"] = "epoch"
else:
    training_params["evaluation_strategy"] = "epoch"

training_args = TrainingArguments(**training_params)

# 6. Create Trainer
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

# 7. Fine-tune the model
print("\nStarting DistilBERT Training...")

start_time = time.time()

trainer.train()

training_time = time.time() - start_time

print("\nTraining Time:", round(training_time, 2), "seconds")

# 8. Print metrics for each epoch
print("\n========== EPOCH METRICS ==========")

for entry in trainer.state.log_history:
    if "eval_accuracy" in entry:
        print(
            f"Epoch {entry.get('epoch', 'N/A')}: "
            f"Accuracy = {entry['eval_accuracy']:.4f}, "
            f"F1 = {entry['eval_f1']:.4f}"
        )

# 9. Evaluate model
print("\n========== VALIDATION EVALUATION ==========")

eval_results = trainer.evaluate()

print("Accuracy:", round(eval_results["eval_accuracy"], 4))
print("F1 Score:", round(eval_results["eval_f1"], 4))

# 10. Confusion matrix
predictions = trainer.predict(val_data)

y_pred = np.argmax(predictions.predictions, axis=1)

cm = confusion_matrix(
    y_val,
    y_pred,
    labels=list(range(num_labels))
)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_val,
    y_pred,
    labels=list(range(num_labels)),
    target_names=label_names,
    zero_division=0
))

# 11. Save model and tokenizer
save_path = "./saved_emotion_model"

trainer.save_model(save_path)
tokenizer.save_pretrained(save_path)

print("\nModel and Tokenizer Saved Successfully!")

# 12. Reload model using pipeline
classifier = pipeline(
    "text-classification",
    model=save_path,
    tokenizer=save_path,
    device=-1
)

print("\nModel Reloaded Successfully!")

# 13. Test five new sentences
test_sentences = [
    "I am feeling very happy today",
    "I am extremely sad and lonely",
    "I am angry about what happened",
    "I am scared of the dark",
    "I feel surprised by this wonderful news"
]

print("\n========== FIVE NEW SENTENCE PREDICTIONS ==========")

for sentence in test_sentences:
    result = classifier(sentence)[0]

    print("\nSentence:", sentence)
    print("Predicted Label:", result["label"])
    print("Confidence:", round(result["score"], 4))

# 14. TF-IDF + Logistic Regression baseline
print("\n========== TF-IDF BASELINE ==========")

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

baseline = LogisticRegression(max_iter=1000)

baseline_start = time.time()
baseline.fit(X_train_tfidf, y_train)
baseline_time = time.time() - baseline_start

baseline_predictions = baseline.predict(X_val_tfidf)

baseline_accuracy = accuracy_score(y_val, baseline_predictions)
baseline_f1 = f1_score(
    y_val,
    baseline_predictions,
    average="weighted"
)

print("TF-IDF Accuracy:", round(baseline_accuracy, 4))
print("TF-IDF F1 Score:", round(baseline_f1, 4))
print("TF-IDF Training Time:", round(baseline_time, 2), "seconds")

# 15. Final comparison
print("\n========== FINAL MODEL COMPARISON ==========")

print("DistilBERT Accuracy:", round(eval_results["eval_accuracy"], 4))
print("TF-IDF Accuracy:", round(baseline_accuracy, 4))

print("DistilBERT F1:", round(eval_results["eval_f1"], 4))
print("TF-IDF F1:", round(baseline_f1, 4))

print("\n========== TASK 2 COMPLETED ==========")
