
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np

app = Flask(__name__)

model = load_model('model.h5')

with open('token.p', 'rb') as f:
    data = pickle.load(f)
    tokenizer = data['Tokeniser']
    max_len = data['Max_Len'] 


input_length = max_len - 1

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        text = request.json.get('text', '').strip()

        if not text:
            return jsonify({'error': 'No input text provided'}), 400

        
        seq = tokenizer.texts_to_sequences([text])[0]   # Convert input text to sequence of tokens

        # Pad sequence to match training input shape
        seq = pad_sequences([seq], maxlen=input_length, padding='pre')

        # Predict next word probabilities
        predicted_probs = model.predict(seq, verbose=0)[0]

        # Top-1 prediction
        predicted_index = np.argmax(predicted_probs)
        predicted_word = tokenizer.index_word.get(predicted_index, '')

        # Top-5 predictions (optional, nicer UX)
        top_indices = predicted_probs.argsort()[-5:][::-1]
        top_words = [tokenizer.index_word.get(i, '') for i in top_indices if i in tokenizer.index_word]

        return jsonify({
            'prediction': predicted_word,
            'top_predictions': top_words
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=False)