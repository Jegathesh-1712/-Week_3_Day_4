
from transformers import AutoTokenizer, pipeline

print("\n========== TASK 1: TOKENIZERS AND PIPELINES ==========")

# PART 1: TOKENIZATION
print("\n--- PART 1: TOKENIZATION ---")

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

sentences = [
    "I am learning Deep Learning.",
    "Python is a powerful programming language.",
    "Natural Language Processing is interesting."
]

for sentence in sentences:
    tokens = tokenizer.tokenize(sentence)
    encoded = tokenizer(sentence)

    print("\nSentence:", sentence)
    print("Tokens:", tokens)
    print("Input IDs:", encoded["input_ids"])
    print("Attention Mask:", encoded["attention_mask"])


# PART 2: RARE WORD SUBWORD SPLITTING
print("\n--- PART 2: RARE WORD SPLITTING ---")

rare_word = "antidisestablishmentarianism"

print("Rare Word:", rare_word)
print("Subword Tokens:", tokenizer.tokenize(rare_word))


# PART 3: SENTIMENT ANALYSIS
print("\n--- PART 3: SENTIMENT ANALYSIS ---")

sentiment = pipeline("sentiment-analysis")

sentences = [
    "I love learning Python.",
    "This movie is amazing.",
    "I am very disappointed.",
    "The service was terrible.",
    "Today is a wonderful day."
]

for sentence in sentences:
    result = sentiment(sentence)[0]

    print("\nSentence:", sentence)
    print("Label:", result["label"])
    print("Score:", round(result["score"], 4))


# PART 4: NAMED ENTITY RECOGNITION
print("\n--- PART 4: NAMED ENTITY RECOGNITION ---")

ner = pipeline(
    "ner",
    aggregation_strategy="simple"
)

text = (
    "Ravi from Yoho Technologies paid "
    "Rs. 45000 in Chennai on 12 March"
)

entities = ner(text)

print("Input Text:", text)
print("\nExtracted Entities:")

for entity in entities:
    print(
        "Entity:", entity["word"],
        "| Label:", entity["entity_group"],
        "| Score:", round(entity["score"], 4)
    )


# PART 5: ZERO-SHOT CLASSIFICATION
print("\n--- PART 5: ZERO-SHOT CLASSIFICATION ---")

classifier = pipeline("zero-shot-classification")

ticket = (
    "I cannot log in to my account because "
    "the password reset is not working."
)

categories = ["Billing", "Technical", "Account"]

result = classifier(
    ticket,
    candidate_labels=categories
)

print("Ticket:", ticket)
print("\nClassification Results:")

for label, score in zip(
    result["labels"],
    result["scores"]
):
    print(label, ":", round(score, 4))

print("\n========== TASK 1 COMPLETED ==========")
