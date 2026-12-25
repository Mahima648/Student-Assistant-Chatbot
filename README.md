# 🤖 Student Assistant Chatbot

A Python-based conversational chatbot that uses Natural Language Processing (NLP) and a PyTorch feedforward neural network to classify user intents and generate predefined responses.

![Python](https://img.shields.io/badge/Python-3.7%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange?logo=pytorch)
![NLTK](https://img.shields.io/badge/NLP-NLTK-green)
![Status](https://img.shields.io/badge/Status-Learning%20Project-blue)

## 📌 Overview

The Student Assistant Chatbot is an intent-classification-based conversational system.

It processes user messages, extracts meaningful words using NLP preprocessing, and predicts the corresponding intent through a neural network.

Based on the predicted intent, the chatbot selects an appropriate response from a predefined response dataset.

## ✨ Features

- Natural Language Processing using NLTK.
- Text tokenization and stemming.
- Bag-of-Words feature extraction.
- Intent classification using PyTorch.
- Feedforward Neural Network architecture.
- Confidence-based response selection.
- Customizable intents and responses.
- Model retraining with new training data.
- Command-line chatbot interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Neural network and model training |
| NLTK | Text preprocessing |
| NumPy | Numerical operations |
| JSON | Intent dataset storage |

## 📂 Project Structure

```text
Student-Assistant-Chatbot/
│
├── chat.py          # Chatbot interface and predictions
├── train.py         # Model training script
├── model.py         # Neural network architecture
├── nltk_utils.py    # NLP preprocessing functions
├── intents.json     # Intent patterns and responses
├── data.pth         # Saved trained model
├── README.md        # Project documentation
└── requirements.txt # Project dependencies
```

## 🧠 Model Architecture

The chatbot uses a three-layer feedforward neural network.

```text
User Input
    |
    v
Tokenization and Stemming
    |
    v
Bag of Words
    |
    v
Input Layer
    |
    v
Hidden Layer (8 neurons)
    |
    v
Hidden Layer (8 neurons)
    |
    v
Output Layer
    |
    v
Predicted Intent
    |
    v
Chatbot Response
```

### Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 1000 |
| Batch Size | 8 |
| Learning Rate | 0.001 |
| Hidden Size | 8 |
| Optimizer | Adam |
| Loss Function | Cross Entropy Loss |

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the project

```bash
cd Student-Assistant-Chatbot
```

### 3. Install dependencies

```bash
pip install torch nltk numpy
```

### 4. Download NLTK data

```python
import nltk
nltk.download('punkt')
```

## 🚀 How to Run

### Step 1: Train the model

```bash
python train.py
```

The training script processes the intent dataset and saves the trained model in `data.pth`.

### Step 2: Start the chatbot

```bash
python chat.py
```

### Example Conversation

```text
Let's chat! (type 'quit' to exit)

You: Hello
Sam: Hi there! How can I help?

You: quit
```

## 📊 Customizing the Chatbot

You can add new intents by modifying `intents.json`.

Example:

```json
{
  "tag": "greeting",
  "patterns": [
    "Hello",
    "Hi",
    "Hey"
  ],
  "responses": [
    "Hello! How can I help you?",
    "Hi there!"
  ]
}
```

After adding new intents, retrain the model:

```bash
python train.py
```

## ⚠️ Current Limitations

- Uses predefined responses rather than generative AI.
- Does not maintain conversational context.
- Predictions depend on the training vocabulary.
- Requires retraining when new intents are added.
- Performance depends on the quality and quantity of training data.

## 🔮 Future Improvements

- Integrate Retrieval-Augmented Generation (RAG).
- Add contextual conversation memory.
- Explore transformer-based language models.
- Develop a web-based chatbot interface.
- Improve intent classification accuracy.
- Add a larger and more diverse training dataset.

## 👨‍💻 Contributions

This repository is being maintained and improved through individual development and experimentation.

Future improvements and additional features will be documented through Git commits.
