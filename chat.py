
import random
import json
import torch

from model import NeuralNet
from nltk_utils import bag_of_words, tokenize

# Select device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load intents
with open('intents.json', 'r', encoding='utf-8') as json_data:
    intents = json.load(json_data)

# Load trained model
FILE = "data.pth"
data = torch.load(FILE, map_location=device)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]

all_words = data['all_words']
tags = data['tags']
model_state = data["model_state"]

# Create neural network
model = NeuralNet(input_size, hidden_size, output_size).to(device)
model.load_state_dict(model_state)
model.eval()

bot_name = "Sam"

# Confidence threshold
CONFIDENCE_THRESHOLD = 0.75

print("=" * 50)
print("       STUDENT ASSISTANT CHATBOT")
print("=" * 50)
print("Hello! I am Sam, your student assistant.")
print("Ask me about studies, exams, programming and AI.")
print("Type 'quit' to exit.")
print("=" * 50)

while True:

    # Take input from user
    sentence = input("\nYou: ").strip()

    # Exit condition
    if sentence.lower() == "quit":
        print(f"{bot_name}: Goodbye! Keep learning and have a great day.")
        break

    # Handle empty input
    if not sentence:
        print(f"{bot_name}: Please enter a question.")
        continue

    # Tokenize sentence
    sentence_tokens = tokenize(sentence)

    # Check whether input contains known words
    known_words = [
        word for word in sentence_tokens
        if word in all_words
    ]

    if not known_words:
        print(
            f"{bot_name}: I am not sure how to answer that. "
            "Try asking about studies, exams, programming or Machine Learning."
        )
        continue

    # Convert sentence into Bag of Words
    X = bag_of_words(sentence_tokens, all_words)
    X = X.reshape(1, X.shape[0])
    X = torch.from_numpy(X).float().to(device)

    # Predict intent
    with torch.no_grad():
        output = model(X)

        probabilities = torch.softmax(output, dim=1)

        probability, predicted = torch.max(
            probabilities, dim=1
        )

    confidence = probability.item()
    predicted_tag = tags[predicted.item()]

    # Find matching intent
    matching_intent = next(
        (
            intent for intent in intents['intents']
            if intent["tag"] == predicted_tag
        ),
        None
    )

    # Confidence-based response
    if confidence >= CONFIDENCE_THRESHOLD and matching_intent:

        response = random.choice(
            matching_intent["responses"]
        )

        print(f"{bot_name}: {response}")

    else:
        print(
            f"{bot_name}: I am not completely sure what you mean. "
            "Could you please rephrase your question?"
        )
        print(
            "You can ask me about exam preparation, "
            "study tips, programming or career guidance."
        )
