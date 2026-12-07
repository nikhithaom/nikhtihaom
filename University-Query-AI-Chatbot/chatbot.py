import pickle
import numpy as np
import random
import re
import nltk

from nltk.stem import PorterStemmer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

stemmer = PorterStemmer()

model = load_model("chatbot_model.h5")

tokenizer = pickle.load(open("tokenizer.pkl","rb"))
encoder = pickle.load(open("label_encoder.pkl","rb"))
responses = pickle.load(open("responses.pkl","rb"))

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    words = nltk.word_tokenize(text)
    words = [stemmer.stem(w) for w in words]
    return " ".join(words)
print("Chatbot is ready! Type 'quit' to stop.")
while True:
    user = input("You: ")
    if user.lower() == "quit":
        break
    text = preprocess(user)
    seq = tokenizer.texts_to_sequences([text])
    seq = pad_sequences(seq,maxlen=20)
    prediction = model.predict(seq)
    tag = encoder.inverse_transform([np.argmax(prediction)])
    reply = random.choice(responses[tag[0]])
    print("Bot:",reply)