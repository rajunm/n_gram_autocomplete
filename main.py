import os
import nltk
from nltk.corpus import brown
import streamlit as st

from src.data_utils import get_tokenized_data, preprocess_data
from src.prediction import suggest_a_word, make_probability_matrix
from src.n_gram import count_n_grams


# ----------- Set path for nltk to download and load from the root dir -------

# Define your local path
local_path = os.getcwd() + '/nltk_data'

# IMPORTANT: You must tell NLTK where to look for it later
nltk.data.path.append(local_path)


# ------------ Load Data for creating the vocabulary -------------------------
@st.cache_resource
def load_data(n=2):
    """Load and preprocess the data, and create the n-gram counts and vocabulary for the autocomplete system.
    Args:
        n: The 'n' in n-gram, which determines how many previous words to consider for predicting the next word.
        Returns:
            Tuple of (n-gram counts, (n+1)-gram counts, vocabulary)
    """
    # Download the resource to that specific folder
    nltk.download('punkt_tab', download_dir=local_path)
    nltk.download('brown', download_dir=local_path)
    # Using the 'news' and 'editorial' categories for "regular" English
    sentences = brown.sents(categories=['news', 'editorial', 'reviews'])
    corpus_path = os.path.join('data', 'en_US.twitter.txt')   # en_US.twitter.txt corpus.txt
 
    if not os.path.exists(corpus_path):                              
        corpus_path = os.path.join('data', 'corpus.txt')             # Get a dataset from NLTK
        with open(corpus_path, 'w', encoding='utf-8') as f:
            for sent in sentences:
                f.write(" ".join(sent) + "\n")

    with open(corpus_path, 'r', encoding='utf-8') as file:    # 'data/en_US.twitter.txt'
        data = file.read()

    tokenized_data = get_tokenized_data(data)

    minimum_freq = 1
    processed_data, vocabulary = preprocess_data(tokenized_data, minimum_freq)
    vocabulary = list(set(vocabulary))
    ngram_counts = count_n_grams(processed_data, n)   
    n_plus_1_gram_counts = count_n_grams(processed_data, n+1) 
    return ngram_counts, n_plus_1_gram_counts, vocabulary

    # We use n=4 for the n-gram model, which means we will be looking at sequences of 4 words to predict the next word                         
                                                    

# ----------- Predict words based on the provided words -----------------------  

n=2
ngram_counts, n_plus_1_gram_counts, vocabulary = load_data(n=n)

# prob_matrix = make_probability_matrix(n_plus_1_gram_counts, vocabulary, k=1.0)
# prob_matrix.to_csv("prob_matrix.csv")  

st.set_page_config(page_title="NLP Autocomplete System")
st.title("N-Gram Autocomplete")
st.write(f"The algorithm uses an n-gram model with n={n} to predict the next word based on the words you type.")

if "input_box" not in st.session_state:
    st.session_state.input_box = ""

def add_suggestion(word):
    st.session_state.input_box += f" {word}"

@st.fragment
def prediction_zone():
    user_input = st.text_area("Enter a sequence of words:", key="input_box", height=150)  #value=st.session_state.user_text,
    #st.session_state.input_box = user_input

    input_tokens = user_input  #.strip().split()

    if input_tokens:
        with st.status("Analyzing text...", expanded=True) as status:
            st.write("Getting the next word suggestion based on your input...")
            predicted_word, _ = suggest_a_word(input_tokens, ngram_counts, n_plus_1_gram_counts, vocabulary, k=1.0)

            if predicted_word:
                status.update(label="Prediction ready!", state="complete", expanded=True)
                #st.write(f"**Suggested next word:**")
                st.button(f"Accept '{predicted_word}'", 
                on_click=add_suggestion, 
                args=(predicted_word,))
            else:
                status.update(label="No matches found.", state="error", expanded=True)

prediction_zone()

st.sidebar.markdown("""
### How to use:
1. Start typing in the box.
2. Click outside the box to trigger the prediction.
3. If a suggestion appears, click the **button** to accept it.
4. If you don't like it, continue typing!
""")