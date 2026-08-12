import os
import pickle
import numpy as np
from flask import Flask, request, jsonify, render_template_string
import tensorflow as tf

# Import Keras legacy Tokenizer class for unpickling compatibility
from keras.src.legacy.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# File paths in your project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model.pkl')
TOKENIZER_PATH = os.path.join(BASE_DIR, 'tokenizer.pkl')

MAX_SEQUENCE_LENGTH = 50

# Load model and tokenizer
model = None
tokenizer = None

def load_assets():
    global model, tokenizer
    if model is None and os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
    if tokenizer is None and os.path.exists(TOKENIZER_PATH):
        with open(TOKENIZER_PATH, 'rb') as f:
            tokenizer = pickle.load(f)

# Load assets on startup
load_assets()

# Single-file HTML/CSS/JS Frontend
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SMS Spam Classifier AI</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap" rel="stylesheet">
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }
        body {
            background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
            color: #f8fafc;
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
        }
        .container {
            width: 100%;
            max-width: 600px;
            background: rgba(30, 41, 59, 0.7);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 24px;
            padding: 36px;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.6);
        }
        h1 {
            font-size: 2rem;
            font-weight: 800;
            text-align: center;
            background: linear-gradient(135deg, #818cf8, #c084fc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }
        p.subtitle {
            text-align: center;
            color: #94a3b8;
            font-size: 0.95rem;
            margin-bottom: 28px;
        }
        textarea {
            width: 100%;
            height: 130px;
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid #475569;
            border-radius: 14px;
            padding: 16px;
            color: #f8fafc;
            font-size: 1rem;
            resize: none;
            outline: none;
            transition: all 0.3s ease;
        }
        textarea:focus {
            border-color: #6366f1;
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.25);
        }
        button {
            width: 100%;
            margin-top: 18px;
            padding: 14px;
            background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
            color: #ffffff;
            border: none;
            border-radius: 14px;
            font-size: 1rem;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 4px 14px rgba(79, 70, 229, 0.4);
        }
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(79, 70, 229, 0.6);
        }
        .result-card {
            display: none;
            margin-top: 24px;
            padding: 20px;
            border-radius: 16px;
            text-align: center;
        }
        .spam {
            background: rgba(220, 38, 38, 0.15);
            border: 1px solid #ef4444;
            color: #fca5a5;
        }
        .ham {
            background: rgba(22, 163, 74, 0.15);
            border: 1px solid #22c55e;
            color: #86efac;
        }
        .badge {
            font-size: 1.5rem;
            font-weight: 800;
            letter-spacing: 1px;
            margin-bottom: 8px;
        }
        .meta {
            color: #cbd5e1;
            font-size: 0.9rem;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🛡️ SMS Spam Classifier</h1>
        <p class="subtitle">EC2 Hosted Deep Learning Prediction Engine</p>
        
        <textarea id="messageInput" placeholder="Enter message here..."></textarea>
        <button id="analyzeBtn" onclick="analyzeText()">Analyze Message</button>

        <div id="resultCard" class="result-card">
            <div id="badge" class="badge"></div>
            <p id="meta" class="meta"></p>
        </div>
    </div>

    <script>
        async function analyzeText() {
            const text = document.getElementById('messageInput').value.trim();
            const resultCard = document.getElementById('resultCard');
            const badge = document.getElementById('badge');
            const meta = document.getElementById('meta');
            const btn = document.getElementById('analyzeBtn');

            if (!text) {
                alert("Please enter a message to analyze.");
                return;
            }

            btn.innerText = "Analyzing...";
            btn.disabled = true;

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: text })
                });

                const data = await response.json();
                
                if (data.error) {
                    alert(data.error);
                    return;
                }

                resultCard.style.display = 'block';
                if (data.prediction === "SPAM") {
                    resultCard.className = 'result-card spam';
                    badge.innerText = '🚨 SPAM DETECTED';
                } else {
                    resultCard.className = 'result-card ham';
                    badge.innerText = '✅ HAM (SAFE)';
                }

                meta.innerText = `Output Label: ${data.prediction} | Confidence: ${data.confidence}`;

            } catch (err) {
                alert("Server error. Please try again.");
            } finally {
                btn.innerText = "Analyze Message";
                btn.disabled = false;
            }
        }
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        text = data.get('message', '')
        
        if not text:
            return jsonify({'error': 'No message provided'}), 400

        if model is None or tokenizer is None:
            return jsonify({'error': 'Model or Tokenizer files missing'}), 500

        # Tokenization & Padding
        sequences = tokenizer.texts_to_sequences([text])
        padded_input = pad_sequences(sequences, maxlen=MAX_SEQUENCE_LENGTH, padding='post')

        # Model Inference
        raw_pred = float(model.predict(padded_input, verbose=0)[0][0])

        # Categorical Output
        is_spam = raw_pred > 0.5
        prediction = "SPAM" if is_spam else "HAM"
        confidence = raw_pred if is_spam else (1.0 - raw_pred)

        return jsonify({
            'prediction': prediction,
            'confidence': f"{confidence * 100:.2f}%",
            'score': round(raw_pred, 4)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Listen on 0.0.0.0 so EC2 public IP can access port 5000
    app.run(host='0.0.0.0', port=5000, debug=False)
