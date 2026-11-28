# Also work as LSTM just change the GRU here in title and read the comments carefully.

import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

@st.cache_resource
def load_artifacts():
    """Load the trained model and tokenizer once per app session."""
    loaded_model = load_model('next_word_gru.h5') # To load LSTM model use (next_word_lstm.h5) Model trained till 100 epochs.
    with open('tokenizer.pkl', 'rb') as handle:
        loaded_tokenizer = pickle.load(handle)
    return loaded_model, loaded_tokenizer


@st.cache_data
def load_sample_text():
    """Load the Hamlet corpus text for the scrollable reference box."""
    with open('hamlet.txt', 'r', encoding='utf-8') as file:
        return file.read()


model, tokenizer = load_artifacts()


def predict_next_word(model,tokenizer,text,max_seq_len):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_seq_len:
        token_list = token_list[-(max_seq_len-1):]

    token_list = pad_sequences([token_list], maxlen=max_seq_len-1, padding='pre')
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted,axis=1)
    
    for word,index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word

    return None

st.title('Next word prediction with GRU and Early stopping') # Also work as LSTM just change the GRU here in title and read the comments carefully.
input_text = st.text_input('Enter the sequence of word','To be or not to be')

if st.button('Predict Next Word'):
    max_seq_len = model.input_shape[1]+1
    next_word = predict_next_word(model,tokenizer,input_text,max_seq_len)
    st.write(f'Next word: {next_word}')

st.divider()
st.subheader('Sample Text (hamlet.txt)')
st.caption('Scroll through the corpus below (e.g. "Was (as you know) by Fortinbras of" or "At least the whisper goes so: Our last") and copy any phrase to test above.')
with st.container(height=300):
    st.text(load_sample_text())