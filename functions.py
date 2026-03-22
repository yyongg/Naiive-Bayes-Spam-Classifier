"""
This module contains functions for preprocessing data and
calculating scores for messages based on a probability dictionary.
"""


def preprocess_data(data):
    """
    Preprocesses the data by converting it to lowercase and splitting it into words.

    Args:
        data (pandas.Series): The data to preprocess.

    Returns:
        pandas.Series: The preprocessed data.

    """
    stopwords = {
        "the",
        "is",
        "at",
        "which",
        "on",
        "and",
        "a",
        "to",
        "in",
        "of",
        "for",
        "with",
        "that",
        "by",
        "this",
        "it",
        "from",
        "as",
        "be",
        "are",
        "was",
        "but",
        "or",
        "not",
    }
    data = data.str.lower()  # makes all emails lowercase
    data = data.str.replace(
        r"https?://\S+|www\.\S+", "<URL>", regex=True
    )  # replaces URLS with <URL>
    data = data.str.replace(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "<EMAIL>", regex=True
    )  # replace email addresses with <EMAIL>
    data = data.str.replace(
        r"[^\w\s\'<>]", " ", regex=True
    )  # remove punctuation except for apostrophes
    data = data.str.replace(r"\s+", " ", regex=True).str.strip()
    data = data.str.split()  # tokenize
    data = data.apply(
        lambda tokens: [word for word in tokens if word not in stopwords]
    )  # remove stop words

    return data


def calculate_score(message, probability_dictionary, initial_guess, default_odds):
    """
    Calculates the message's score of a class for the provided dictionary.

    Args:
        message (list): The message to calculate a score for
        probability_dictionary (dictionary): The dictionary with the log odds
            of each word for a class.
        initial_guess (float): Used as a starting point for the calculation
            (i.e. prior probability of class).
        default_odds (float): Log odds used when a word in the message is not in the dictionary.

    Returns:
        float: The calculated score for the message.
    """
    for word in message:
        initial_guess += probability_dictionary.get(word, default_odds)
    return initial_guess
