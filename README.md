# SMS Spam Classifier — Naive Bayes from Scratch

A Naive Bayes classifier built from scratch to detect spam SMS messages using a bag-of-words approach. Achieves **~97% accuracy** on held-out test data.

---

## Overview

This project trains a Naive Bayes classifier on the [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) from Kaggle. The model calculates the conditional probability of each word occurring in spam vs. ham (non-spam) messages, then classifies new messages by comparing their spam and ham scores.

---

## How It Works

1. **Preprocessing** — Messages are cleaned by lowercasing, replacing URLs and emails with `<URL>` and `<EMAIL>` tokens, stripping punctuation, and tokenizing into word lists.
2. **Bag of Words** — Two word-frequency dictionaries are built from the training data: one for spam messages and one for ham messages.
3. **Bayes' Theorem** — For each message, a spam score and ham score are computed using conditional probabilities with Laplace smoothing to handle unseen words. Log probabilities are used for numerical stability.
4. **Classification** — The message is classified as spam if its spam score exceeds its ham score, and ham otherwise.

The core formula used:

```
P(Email | Class) = P(Class) × ∏ P(word_i | Class)

P(Word | Class) = (frequency_word + 1) / (total_words_in_class + unique_words_in_class)
```

---

## Project Structure

```
├── spam_classifier.ipynb   # Main notebook with EDA, training, and evaluation
├── spam.csv                # SMS Spam Collection Dataset
├── functions.py            # preprocess_data() and calculate_score() implementations
└── README.md
```

---

## Requirements

Install dependencies with:

```bash
pip install pandas numpy matplotlib scikit-learn wordcloud
```

---

## Results

| Dataset  | Accuracy |
|----------|----------|
| Training | 98.82%   |
| Testing  | 97.01%   |

---

## Usage

Run the notebook `spam_classifier.ipynb` top to bottom. To test the model on your own message, edit the `message` variable in section 6.4:

```python
message = """
Your custom message here.
"""
```

The model will output whether the message is classified as **Spam** or **Ham**, along with the pre-processed tokens and their respective scores.

---

## Key Design Decisions

- **Laplace smoothing** prevents zero-probability scores for words not seen during training.
- **Log probabilities** are used instead of raw probabilities to avoid numerical underflow when multiplying many small values.
- **URL and email tokenization** (`<URL>`, `<EMAIL>`) preserves meaningful signals that would otherwise be lost by treating each URL as a unique word.
- The dataset is intentionally left imbalanced (~87% ham, ~13% spam), which reflects real-world conditions.
