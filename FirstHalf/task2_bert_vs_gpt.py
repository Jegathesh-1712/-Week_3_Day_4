
import torch
from transformers import (
    AutoTokenizer,
    BertForMaskedLM,
    GPT2LMHeadModel,
    pipeline
)

print("\n========== TASK 2: BERT VS GPT ==========\n")

# ==========================================
# PART 1: BERT - MASKED LANGUAGE MODEL
# ==========================================

print("========== PART 1: BERT ==========")

bert_name = "bert-base-uncased"

bert_tokenizer = AutoTokenizer.from_pretrained(bert_name)

bert_model = BertForMaskedLM.from_pretrained(bert_name)

bert_fill_mask = pipeline(
    "fill-mask",
    model=bert_model,
    tokenizer=bert_tokenizer
)

bert_sentences = [
    "Artificial Intelligence is a [MASK] technology.",
    "Python is a popular [MASK] language.",
    "Deep learning is a part of [MASK]."
]

print("\nBERT Fill-Mask Results:\n")

for sentence in bert_sentences:
    print("Input:", sentence)

    results = bert_fill_mask(sentence, top_k=3)

    for result in results:
        print(
            "Prediction:",
            result["token_str"],
            "| Score:",
            round(result["score"], 4)
        )

    print("-" * 50)


# ==========================================
# PART 2: GPT-2 - TEXT GENERATION
# ==========================================

print("\n========== PART 2: GPT-2 ==========")

gpt_name = "gpt2"

gpt_tokenizer = AutoTokenizer.from_pretrained(gpt_name)

gpt_model = GPT2LMHeadModel.from_pretrained(gpt_name)

gpt_generator = pipeline(
    "text-generation",
    model=gpt_model,
    tokenizer=gpt_tokenizer
)

# GPT-2 has no separate padding token
gpt_tokenizer.pad_token = gpt_tokenizer.eos_token
gpt_model.config.pad_token_id = gpt_tokenizer.eos_token_id

prompts = [
    "Artificial Intelligence is",
    "Python programming helps us",
    "Deep learning can be used for"
]

print("\nGPT-2 Text Generation Results:\n")

for prompt in prompts:
    print("Prompt:", prompt)

    results = gpt_generator(
        prompt,
        max_new_tokens=30,
        temperature=0.7,
        do_sample=True,
        pad_token_id=gpt_tokenizer.eos_token_id,
        num_return_sequences=1
    )

    print("Generated Text:")
    print(results[0]["generated_text"])

    print("-" * 50)


# ==========================================
# PART 3: MODEL PARAMETER COUNTS
# ==========================================

print("\n========== PART 3: MODEL PARAMETERS ==========")

bert_parameters = sum(
    p.numel() for p in bert_model.parameters()
)

gpt_parameters = sum(
    p.numel() for p in gpt_model.parameters()
)

print("BERT Parameters:", f"{bert_parameters:,}")
print("GPT-2 Parameters:", f"{gpt_parameters:,}")

print(
    "\nBERT Parameters (Millions):",
    round(bert_parameters / 1_000_000, 2)
)

print(
    "GPT-2 Parameters (Millions):",
    round(gpt_parameters / 1_000_000, 2)
)


# ==========================================
# PART 4: BERT VS GPT COMPARISON
# ==========================================

print("\n========== PART 4: COMPARISON ==========")

print("""
Feature          BERT                 GPT-2
-------------------------------------------------
Architecture     Encoder              Decoder
Direction        Bidirectional        Left-to-Right
Main Purpose     Understanding        Text Generation
Training Style   Masked Language      Next Token
                 Modeling             Prediction
Applications     Classification,     Chatbots,
                 NER                  Text Writing
""")


# ==========================================
# PART 5: CONCLUSION
# ==========================================

print("\n========== PART 5: CONCLUSION ==========")

print("""
1. BERT is mainly used for understanding text.
2. GPT-2 is mainly used for generating text.
3. BERT uses bidirectional context.
4. GPT-2 predicts the next token from previous tokens.

Model Selection:
Use BERT for text classification and named entity
recognition. Use GPT-2 for text generation, chatbots,
and automatic content creation.
""")

print("\n========== TASK 2 COMPLETED ==========\n")
