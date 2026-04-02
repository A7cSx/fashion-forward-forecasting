"""
transformer.py
==============
Custom sklearn transformer that combines 'Title' and 'Review Text' columns,
then applies spaCy lemmatization before TF-IDF vectorization.
"""

import spacy
from sklearn.base import BaseEstimator, TransformerMixin

# Load spaCy model once at module level (faster than reloading each time)
# Run once in terminal: python -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])


class SpacyTextPreprocessor(BaseEstimator, TransformerMixin):
    """
    Combines 'Title' and 'Review Text' columns, then applies spaCy lemmatization.

    Steps:
        1. Fill nulls with empty string
        2. Concatenate Title + Review Text (lowercased)
        3. Run spaCy pipeline (tokenize + POS tag + lemmatize)
        4. Keep only alphabetic, non-stopword tokens longer than 2 chars
        5. Return list of cleaned strings ready for TfidfVectorizer

    Parameters:
        batch_size (int): Number of texts processed per spaCy batch. Default 500.
    """

    def __init__(self, batch_size: int = 500):
        self.batch_size = batch_size

    def _combine_text(self, X):
        """Concatenate Title and Review Text into a single lowercased string."""
        title  = X["Title"].fillna("").astype(str)
        review = X["Review Text"].fillna("").astype(str)
        return (title + " " + review).str.lower().str.strip()

    def fit(self, X, y=None):
        """No fitting needed — stateless transformer."""
        return self

    def transform(self, X):
        """
        Lemmatize combined text using spaCy.

        Args:
            X (pd.DataFrame): Must contain 'Title' and 'Review Text' columns.

        Returns:
            list[str]: One cleaned string per row.
        """
        combined    = self._combine_text(X).tolist()
        cleaned_docs = []

        for doc in nlp.pipe(combined, batch_size=self.batch_size):
            tokens = [
                token.lemma_
                for token in doc
                if token.is_alpha           # letters only (no numbers / punctuation)
                and not token.is_stop       # remove stopwords ("the", "a", "is" ...)
                and len(token.lemma_) > 2   # skip very short tokens
            ]
            cleaned_docs.append(" ".join(tokens))

        return cleaned_docs
