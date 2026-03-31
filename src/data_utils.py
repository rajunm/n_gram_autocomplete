import re
from nltk import word_tokenize

def split_to_sentences(data):
    """Splits the input data into sentences.
    Args:
        data (str): The input data as a string.
    Returns:
        list: A list of sentences."""
    
    # This pattern looks for: " ' ( ) [ ] { } / \ _
    data = re.sub(r'["\`\'\(\)\[\]\{\}\/\_]', '', data)
    sentences = data.split("\n")

    sentences = [s.strip() for s in sentences]
    sentences = [s for s in sentences if len(s) > 0]

    return sentences

def tokenize_sentences(sentences):
    """Tokenizes the input sentences into words.
    Args:
        sentences (list): A list of sentences.
    Returns:
        list: A list of list of tokens(or words) corresponding to each sentence."""
    tokenized_sentences = []
    for sentence in sentences:
        tokens = word_tokenize(sentence)
        tokenized_sentences.append(tokens)

    return tokenized_sentences

def get_tokenized_data(data):
    """Tokenizes the input data into sentences and then into words.
    Args:
        data (str): The input data as a string.
    Returns:
        list: A list of list of tokens(or words) corresponding to each sentence."""
    sentences = split_to_sentences(data)
    tokenized_sentences = tokenize_sentences(sentences)

    return tokenized_sentences

def count_words(tokenized_sentences):
    """Counts the number of occurrences of each word in the tokenized sentences.
    Args:
        tokenized_sentences (list): A list of list of tokens(or words) corresponding to each sentence.
    Returns:
        dict: A dictionary with the word counts."""
    word_counts = {}
    for sentence in tokenized_sentences:
        for word in sentence:
            if word in word_counts:
                word_counts[word] += 1
            else:
                word_counts[word] = 1
    
    return word_counts

def get_words_with_nplus_frequency(tokenized_sentences, count_threshold):
    """
    Find the words that appear N times or more
    
    Args:
        tokenized_sentences: List of lists of sentences
        count_threshold: minimum number of occurrences for a word to be in the closed vocabulary.
    
    Returns:
        List of words that appear N times or more
    """
    # Initialize an empty list to contain the words that
    # appear at least 'minimum_freq' times.
    closed_vocab = []
    
    # Get the word couts of the tokenized sentences
    # Use the function that you defined earlier to count the words
    word_counts = count_words(tokenized_sentences)
    
    ### START CODE HERE ###
#   UNIT TEST COMMENT: Whole thing can be one-lined with list comprehension
#   filtered_words = None

    # for each word and its count
    for word, cnt in word_counts.items(): # complete this line
        
        # check that the word's count
        # is at least as great as the minimum count
        if cnt >= count_threshold: # complete this line with the proper condition
            
            # append the word to the list
            closed_vocab.append(word) # None
    
    return closed_vocab

def replace_out_of_vocab_words_by_unk_token(tokenized_sentences, vocab, unk_token="<unk>"):
    """
    Replace words that are not in the closed vocabulary with the token provided
    
    Args:
        tokenized_sentences: List of lists of words/tokens corresponding to each sentence
        vocab: List of words in the closed vocabulary
        unk_token: The token to replace out-of-vocab words with

    Returns:
        List of lists of words/tokens with out-of-vocab words replaced by unk_token
    """

    vocab_set = set(vocab)
    replaced_tokenized_sentences = []
    for sentence in tokenized_sentences:
        replaced_sentence = []
        for word in sentence:
            if word in vocab_set:
                replaced_sentence.append(word)
            else:
                replaced_sentence.append(unk_token)
        replaced_tokenized_sentences.append(replaced_sentence)
    
    return replaced_tokenized_sentences


def preprocess_data(train_data, count_threshold, unknown_token="<unk>"):  # test_data
    """
    Preprocess data, i.e.,
        - Find tokens that appear at least N times in the training data.
        - Replace tokens that appear less than N times by "<unk>" both for training and test data.        
    Args:
        train_data, test_data: List of lists of strings.
        count_threshold: Words whose count is less than this are 
                      treated as unknown.
        unknown_token: The token to replace out-of-vocab words with. Default is "<unk>".
    
    Returns:
        Tuple of
        - training data with low frequent words replaced by "<unk>"
        - test data with low frequent words replaced by "<unk>"
        - vocabulary of words that appear n times or more in the training data
    """

    # Get the closed vocabulary using the train data
    vocabulary = get_words_with_nplus_frequency(train_data, count_threshold) 

    # For the train data, replace less common words with "<unk>"
    train_data_replaced = replace_out_of_vocab_words_by_unk_token(train_data, vocabulary, unk_token=unknown_token)
    
    # For the test data, replace less common words with "<unk>"
    # test_data_replaced = replace_out_of_vocab_words_by_unk_token(test_data, vocabulary, unk_token=unknown_token) 

    return train_data_replaced, vocabulary   #test_data_replaced


