import numpy as np
import re
from collections import Counter
import random


def tokenize_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text.split()


def build_vocabulary(tokens, min_count=1):

    word_counts = Counter(tokens)

    vocabulary = [word for word, count in word_counts.items() if count >= min_count]

    word_to_id = {word: i for i, word in enumerate(vocabulary)}
    id_to_word = {i: word for word, i in word_to_id.items()}

    filtered_tokens = [word for word in tokens if word in word_to_id]

    return filtered_tokens, word_to_id, id_to_word


def create_training_pairs(tokens, word_to_id, window_size=2):

    training_pairs = []

    for position, word in enumerate(tokens):

        center_word_id = word_to_id[word]

        left = max(0, position - window_size)
        right = min(len(tokens), position + window_size + 1)

        for context_position in range(left, right):

            if position == context_position:
                continue

            context_word_id = word_to_id[tokens[context_position]]

            training_pairs.append((center_word_id, context_word_id))

    return training_pairs


class Word2Vec:

    def __init__(self, vocab_size, embedding_dim):

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        self.input_embeddings = np.random.randn(vocab_size, embedding_dim) * 0.01
        self.output_embeddings = np.random.randn(vocab_size, embedding_dim) * 0.01

    def sigmoid(self, value):
        return 1 / (1 + np.exp(-value))

    def sample_negative_words(self, positive_word_id, num_samples):

        negative_ids = []

        while len(negative_ids) < num_samples:
            random_id = random.randint(0, self.vocab_size - 1)

            if random_id != positive_word_id:
                negative_ids.append(random_id)

        return negative_ids

    def train_on_pair(self, center_word_id, context_word_id, learning_rate=0.025, num_negative=5):

        center_vector = self.input_embeddings[center_word_id]
        context_vector = self.output_embeddings[context_word_id]

        score = np.dot(context_vector, center_vector)
        probability = self.sigmoid(score)

        loss = -np.log(probability + 1e-10)

        grad_center = (probability - 1) * context_vector
        grad_context = (probability - 1) * center_vector

        self.output_embeddings[context_word_id] -= learning_rate * grad_context

        negative_word_ids = self.sample_negative_words(context_word_id, num_negative)

        for negative_id in negative_word_ids:

            negative_vector = self.output_embeddings[negative_id]

            negative_score = np.dot(negative_vector, center_vector)
            negative_probability = self.sigmoid(negative_score)

            loss -= np.log(1 - negative_probability + 1e-10)

            grad_center += negative_probability * negative_vector
            grad_negative = negative_probability * center_vector

            self.output_embeddings[negative_id] -= learning_rate * grad_negative

        self.input_embeddings[center_word_id] -= learning_rate * grad_center

        return loss


def train_model():

    with open("data.txt", "r", encoding="utf8") as file:
        text_data = file.read()

    tokens = tokenize_text(text_data)

    tokens, word_to_id, id_to_word = build_vocabulary(tokens)

    training_pairs = create_training_pairs(tokens, word_to_id)

    vocab_size = len(word_to_id)

    model = Word2Vec(vocab_size, embedding_dim=50)

    epochs = 100

    for epoch in range(epochs):

        random.shuffle(training_pairs)

        total_loss = 0

        for pair in training_pairs:

            center_id, context_id = pair

            loss = model.train_on_pair(center_id, context_id)

            total_loss += loss

        print("Epoch:", epoch + 1, "Loss:", total_loss)

    np.save("embeddings.npy", model.input_embeddings)

    print("Embeddings saved to embeddings.npy")


if __name__ == "__main__":
    train_model()