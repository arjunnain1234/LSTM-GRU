# Next Word Prediction with LSTM & GRU

A **Streamlit** web application that predicts the next word in a given text sequence using recurrent neural network (**GRU** and **LSTM**) models trained on William Shakespeare's *Hamlet*.

## Live Demo

Try the hosted web app directly: **[https://lstm-gru.streamlit.app/](https://lstm-gru.streamlit.app/)**

## Web App Preview

![Next Word Prediction Web App](assets/app_screenshot.png)

*Streamlit interface predicting the next word (`norway`) for the prompt `"Was (as you know) by Fortinbras of"` using the GRU model.*

## Examples to Try

Try these prompts from *Hamlet* in the Streamlit app:

| Input Sequence | GRU Prediction (`next_word_gru.h5`) | LSTM Prediction (`next_word_lstm.h5`) |
| --- | --- | --- |
| `Was (as you know) by Fortinbras of` | `norway` | `ignorance` |
| `At least the whisper goes so: Our last` | `king` | `king` |
| `To be or not to be` *(default in `app.py`)* | `that` | `buried` |

## Project Structure

```text
lstmRNN/
├── app.py                   # Streamlit web app for next-word inference
├── nxtwprd.ipynb            # Notebook for preprocessing, training, and saving models
├── hamlet.txt               # Shakespeare's Hamlet corpus (NLTK Gutenberg)
├── next_word_gru.h5         # Pre-trained GRU model
├── next_word_lstm.h5        # Pre-trained LSTM model
├── tokenizer.pkl            # Fitted Keras Tokenizer
├── requirements.txt         # Runtime dependencies for Streamlit app
├── assets/
│   └── app_screenshot.png   # Screenshot of the running Streamlit app
└── README.md                # Project documentation
```

## Dataset & Preprocessing

1. **Corpus**: Loaded from NLTK's Gutenberg collection (`shakespeare-hamlet.txt`) and saved to `hamlet.txt` (4,922 lines).
2. **Tokenization**: Lowercased text tokenized with `tensorflow.keras.preprocessing.text.Tokenizer`, producing a vocabulary of **4,818** tokens (`len(tokenizer.word_index) + 1`), saved to `tokenizer.pkl`.
3. **Sequence Generation**: Line-by-line n-gram sequences (`token_list[:i+1]`), pre-padded to `max_seq_len = 14` (`13` input tokens + `1` target token).
4. **Train / Validation Split**: 80% training and 20% validation via `train_test_split`, with one-hot encoded target labels.

## Model Architectures

Both saved models share the same embedding dimension, sequence length, dropout rate, and output layer, differing in the recurrent layer type:

### GRU Model (`next_word_gru.h5` — 1,157,418 parameters)

- `Embedding(input_dim=4818, output_dim=100, input_length=13)`
- `GRU(150, return_sequences=True)`
- `Dropout(0.2)`
- `GRU(100)`
- `Dense(4818, activation='softmax')`

### LSTM Model (`next_word_lstm.h5` — 1,219,418 parameters)

- `Embedding(input_dim=4818, output_dim=100, input_length=13)`
- `LSTM(150, return_sequences=True)`
- `Dropout(0.2)`
- `LSTM(100)`
- `Dense(4818, activation='softmax')`

Both models were compiled with `categorical_crossentropy` loss and the `adam` optimizer, and trained for `100` epochs.

## Getting Started

### Prerequisites

The models and notebook were built with Python 3.11 and TensorFlow `2.15.0`. Install the app dependencies:

```bash
pip install -r requirements.txt
```

*(If running [nxtwprd.ipynb](nxtwprd.ipynb) to retrain the models, also install `pandas`, `nltk`, and `scikit-learn`.)*

### Run the Streamlit App

```bash
streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

### Switching Between GRU and LSTM

By default, `app.py` loads `next_word_gru.h5`. To switch to the LSTM model, update `load_model(...)` inside `load_artifacts()` (and optionally `st.title(...)`) in `app.py`:

```python
loaded_model = load_model('next_word_lstm.h5')
```
