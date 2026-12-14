
from transformers import pipeline

print("\n========== BONUS: MULTILINGUAL NLP ==========\n")

# Load multilingual sentiment analysis model
model_name = "nlptown/bert-base-multilingual-uncased-sentiment"

classifier = pipeline(
    "sentiment-analysis",
    model=model_name
)

# Test sentences in different languages
sentences = [
    "This movie is absolutely wonderful!",
    "Este producto es excelente!",
    "Ce film est fantastique!",
    "Dieser Film ist sehr gut!",
    "Questo prodotto è fantastico!"
]

print("MULTILINGUAL SENTIMENT ANALYSIS\n")

for sentence in sentences:
    result = classifier(sentence)

    print("Text:", sentence)
    print("Sentiment:", result[0]["label"])
    print("Confidence:", round(result[0]["score"], 4))
    print("-" * 50)

print("\n========== BONUS TASK COMPLETED ==========\n")
