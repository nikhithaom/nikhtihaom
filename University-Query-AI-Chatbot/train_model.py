import json
import numpy as np
import pickle
import nltk
import re

nltk.download('punkt')
nltk.download('punkt_tab')
from nltk.stem import PorterStemmer
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout
from sklearn.preprocessing import LabelEncoder

nltk.download('punkt')

stemmer = PorterStemmer()

# Load dataset
with open("intents.json") as file:
    data = json.load(file)

sentences = []
labels = []
responses = {}

for intent in data["intents"]:
    tag = intent["tag"]
    responses[tag] = intent["responses"]

    for pattern in intent["patterns"]:
        pattern = pattern.lower()
        pattern = re.sub(r"[^\w\s]", "", pattern)

        words = nltk.word_tokenize(pattern)
        words = [stemmer.stem(w) for w in words]

        sentences.append(" ".join(words))
        labels.append(tag)

# Encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(labels)

# Tokenization
tokenizer = Tokenizer(num_words=10000)
tokenizer.fit_on_texts(sentences)

X = tokenizer.texts_to_sequences(sentences)
X = pad_sequences(X, maxlen=20)

# Save tokenizer & label encoder
pickle.dump(tokenizer, open("tokenizer.pkl", "wb"))
pickle.dump(encoder, open("label_encoder.pkl", "wb"))
pickle.dump(responses, open("responses.pkl", "wb"))

# CNN Model
model = Sequential()

model.add(Embedding(10000,128,input_length=20))
model.add(Conv1D(128,5,activation='relu'))
model.add(GlobalMaxPooling1D())
model.add(Dense(64,activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(len(set(labels)),activation='softmax'))

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.fit(X,y,epochs=80,batch_size=16)

model.save("chatbot_model.h5")

print("Model trained and saved successfully.")