# Also work as LSTM just change the GRU here in title and read the comments carefully.

import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model('next_word_gru.h5') # To load LSTM model use (next_word_lstm.h5) Model trained till 100 epochs.

with open('tokenizer.pkl', 'rb') as handle:
    tokenizer = pickle.load(handle)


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