import pickle
import numpy as np
import random
import re
import nltk
from flask import Flask, render_template, request, jsonify, session
from nltk.stem import PorterStemmer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
stemmer = PorterStemmer()
app = Flask(__name__)
app.secret_key = "chatbot_secret_key"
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
def get_response(user_input):
    text = preprocess(user_input)
    seq = tokenizer.texts_to_sequences([text])
    seq = pad_sequences(seq,maxlen=20)
    prediction = model.predict(seq)
    tag = encoder.inverse_transform([np.argmax(prediction)])
    reply = random.choice(responses[tag[0]])
    # Save conversation memory
    if "history" not in session:
        session["history"] = []
    session["history"].append({
        "user": user_input,
        "bot": reply
    })
    # keep only last 5 messages
    session["history"] = session["history"][-5:]
    return reply
@app.route("/")
def home():
    return render_template("index.html")
@app.route("/get", methods=["POST"])
def chatbot_response():
    user_message = request.form["message"]
    reply = get_response(user_message)
    return jsonify({"reply": reply})
if __name__ == "__main__":
    app.run(debug=True)
@app.route("/history")
def history():
    return jsonify(session.get("history", []))