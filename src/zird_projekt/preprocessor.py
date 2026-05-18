import re
import string
import pandas as pd
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


class TextPreprocessor:
    """Hermetyzuje logikę przetwarzania języka naturalnego."""

    def __init__(self):
        # Pobieranie niezbędnych zasobów
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)
        nltk.download("stopwords", quiet=True)
        nltk.download("wordnet", quiet=True)

        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        """Przetwarza i czyści pojedynczy ciąg znaków."""
        # 1. Usunięcie tagów HTML
        text = BeautifulSoup(text, "html.parser").get_text()

        # 2. Lowercase
        text = text.lower()

        # 3. Usunięcie interpunkcji
        text = text.translate(str.maketrans("", "", string.punctuation))

        # 4. Normalizacja whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # 5. Tokenizacja
        tokens = word_tokenize(text)

        # 6 i 7. Lematyzacja oraz usunięcie stop words
        clean_tokens = [
            self.lemmatizer.lemmatize(word)
            for word in tokens
            if word not in self.stop_words
        ]

        return " ".join(clean_tokens)

    def process_dataframe(
        self,
        df: pd.DataFrame,
        source_col: str = "review",
        target_col: str = "review_clean",
    ) -> pd.DataFrame:
        """Aplikuje czyszczenie do całej ramki danych, zwracając nową."""
        print(
            "Rozpoczęcie preprocessingu tekstu (może to zająć chwilę w zależności od sprzętu)..."
        )
        df_processed = df.copy()
        df_processed[target_col] = df_processed[source_col].apply(self.clean_text)
        return df_processed
