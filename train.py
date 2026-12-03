
import numpy as np

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Model

from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Embedding
)

# ------------------
# Load Dataset
# ------------------

questions = []
answers = []

with open(
    "data/conversations.txt",
    encoding="utf-8"
) as f:

    for line in f:

        if "\t" in line:

            q, a = line.strip().split("\t")

            questions.append(q.lower())
            answers.append(a.lower())

# ------------------
# Tokenizer
# ------------------

tokenizer = Tokenizer()

tokenizer.fit_on_texts(
    questions + answers
)

vocab_size = len(
    tokenizer.word_index
) + 1

# ------------------
# Sequences
# ------------------

encoder_input_data = tokenizer.texts_to_sequences(
    questions
)

decoder_input_data = tokenizer.texts_to_sequences(
    answers
)

max_len = max(
    max(len(x) for x in encoder_input_data),
    max(len(x) for x in decoder_input_data)
)

encoder_input_data = pad_sequences(
    encoder_input_data,
    maxlen=max_len,
    padding="post"
)

decoder_input_data = pad_sequences(
    decoder_input_data,
    maxlen=max_len,
    padding="post"
)

decoder_target_data = np.expand_dims(
    decoder_input_data,
    -1
)

# ------------------
# Encoder
# ------------------

encoder_inputs = Input(
    shape=(max_len,)
)

encoder_embedding = Embedding(
    vocab_size,
    64
)(encoder_inputs)

encoder_lstm = LSTM(
    128,
    return_state=True
)

_, state_h, state_c = encoder_lstm(
    encoder_embedding
)

encoder_states = [
    state_h,
    state_c
]

# ------------------
# Decoder
# ------------------

decoder_inputs = Input(
    shape=(max_len,)
)

decoder_embedding = Embedding(
    vocab_size,
    64
)(decoder_inputs)

decoder_lstm = LSTM(
    128,
    return_sequences=True,
    return_state=True
)

decoder_outputs, _, _ = decoder_lstm(
    decoder_embedding,
    initial_state=encoder_states
)

decoder_dense = Dense(
    vocab_size,
    activation="softmax"
)

decoder_outputs = decoder_dense(
    decoder_outputs
)

# ------------------
# Model
# ------------------

model = Model(
    [encoder_inputs, decoder_inputs],
    decoder_outputs
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ------------------
# Train
# ------------------

model.fit(
    [encoder_input_data,
     decoder_input_data],
    decoder_target_data,
    epochs=50,
    batch_size=2
)

# ------------------
# Save
# ------------------

model.save(
    "models/chatbot_model.h5"
)

print("\nModel Saved Successfully!")
import pickle

with open(
    "models/tokenizer.pkl",
    "wb"
) as f:
    pickle.dump(tokenizer, f)

print("Tokenizer Saved!")