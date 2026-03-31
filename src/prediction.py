import re
import random
from src.n_gram import estimate_probabilities, make_count_matrix


def make_probability_matrix(n_plus1_gram_counts, vocabulary, k):
    """Make a probability matrix for all the n-grams and (n+1)-grams in the data using k-smoothing
    Args:        n_plus1_gram_counts: Dictionary of counts of (n+1)-grams for all the words in the vocabulary
        vocabulary: List of words from our data
        k: positive constant, smoothing parameter
        Returns: A probability matrix for all the n-grams and (n+1)-grams in the data using k-smoothing"""
    count_matrix = make_count_matrix(n_plus1_gram_counts, vocabulary)
    count_matrix += k
    prob_matrix = count_matrix.div(count_matrix.sum(axis=1), axis=0)
    return prob_matrix


def suggest_a_word(previous_tokens, n_gram_counts, n_plus1_gram_counts, vocabulary, k=1.0):
    """
    Get suggestion for the next word
    
    Args:
        previous_tokens: The sentence you input where each token is a word. Must have length >= n 
        n_gram_counts: Dictionary of counts of n-grams for all the words in the vocabulary
        n_plus1_gram_counts: Dictionary of counts of (n+1)-grams for all the words in the vocabulary
        vocabulary: List of words from our data
        k: positive constant, smoothing parameter
        
    Returns:
        A tuple of 
          - string of the most likely next word
          - corresponding probability
    """
    
    # length of previous words
    n = len(list(n_gram_counts.keys())[0])

    # This regex splits by . ! or ? followed by a space or end of string
    sentences = re.split(r'(?<=[.!?])\s+', previous_tokens.strip())
    last_sentence = sentences[-1] if sentences else "I"  # Default to "I" if there are no sentences
    tokens = last_sentence.lower().split()

    # append "start token" on "previous_tokens"
    required_tokens = ['<s>'] * n + tokens
    
    # From the words that the user already typed get the most recent 'n' words as the previous n-gram 
    previous_n_gram = required_tokens[-n:]
    print(f"Previous tokens: {previous_n_gram}")

    # Estimate the probabilities of each word in the vocabulary being the next word 
    probabilities = estimate_probabilities(previous_n_gram,
                                           n_gram_counts, n_plus1_gram_counts,
                                           vocabulary, k=k)
    
    # Initialize suggested word to None
    # This will be set to the word with highest probability
    suggestion = None
    
    # Initialize the highest word probability to 0 and update it as we find words with higher probabilities in the loop below
    max_prob = 0
        
    suggestion_dict ={k: v for k, v in sorted(probabilities.items(), key=lambda item: item[1], reverse=True)}

    # Select one of the top 2 suggestions randomly to show to the user
    suggestion, max_prob =random.choice(list(suggestion_dict.items())[:2])
    print(f"Suggestion: {suggestion}, Probability: {max_prob}")

    #print("First and last predictions: ", list(suggestion_dict.items())[0], list(suggestion_dict.items())[-1])

    return suggestion, max_prob