# Next Word Predictor 🔮

A web app that predicts the next word in a sentence using an LSTM neural network trained on classic literature text. Type a sentence and get real-time predictions for the most likely next word — powered by TensorFlow/Keras and served through a Flask backend.

## Features

- LSTM-based language model trained on *The Adventures of Sherlock Holmes* (Project Gutenberg)
- Flask REST API (`/predict`) for real-time next-word prediction
- Returns both the top prediction and the top-5 most likely next words
- Simple, clean web interface for typing input and viewing predictions

## Tech Stack

- **Backend:** Python, Flask
- **Model:** TensorFlow / Keras (Embedding + LSTM + Dense/Softmax)
- **Frontend:** HTML (Jinja2 templates)
- **Training:** Jupyter Notebook

## Project Structure

```
Next_Word_Predictor/
├── app.py                     # Flask app: loads model & tokenizer, serves predictions
├── model.h5                   # Trained Keras LSTM model
├── token.p                    # Pickled tokenizer + max sequence length
├── Next_word_Project.ipynb    # Notebook: data prep, tokenization, model training
├── templates/
│   └── index.html             # Web UI
├── requirements.txt
├── .gitignore
└── README.md
```

## How It Works

1. Raw text is cleaned (lowercased, punctuation/symbols stripped) and tokenized using Keras' `Tokenizer`.
2. Sentences are split into progressively longer input sequences (n-grams) and padded to a fixed length.
3. An `Embedding → LSTM → LSTM → Dense(softmax)` model is trained to predict the next word given a sequence of preceding words.
4. The trained model (`model.h5`) and tokenizer (`token.p`) are loaded by the Flask app to serve live predictions at inference time.

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/charan-d11/Next_Word_Predictor.git
   cd Next_Word_Predictor
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

   If `requirements.txt` isn't present yet, install manually:
   ```bash
   pip install flask tensorflow numpy
   ```

### Running the App

```bash
python app.py
```

Then open your browser to `http://127.0.0.1:5000`.

### Usage

1. Enter a partial sentence into the input box.
2. The app sends your text to the `/predict` endpoint.
3. It returns the single most likely next word, plus a top-5 list of candidates.

## Retraining the Model

To retrain on your own text corpus, open `Next_word_Project.ipynb` and:
1. Replace the input text with your own dataset.
2. Run all cells to clean the text, tokenize it, build input sequences, and train the model.
3. This regenerates `model.h5` and `token.p`, which `app.py` will load automatically.

## Acknowledgements

- Training text: *The Adventures of Sherlock Holmes* by Arthur Conan Doyle, via Project Gutenberg.
