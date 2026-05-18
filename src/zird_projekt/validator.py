import pandas as pd


class DataValidator:
    """Odpowiada za podstawowe reguły czyszczenia i walidacji danych wejściowych."""

    def __init__(self, min_review_length: int = 20):
        self.min_review_length = min_review_length

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        print("Rozpoczęcie walidacji danych...")
        initial_len = len(df)

        # 1. Usunięcie wierszy z nullami
        df = df.dropna(subset=["review", "sentiment"])

        # 2. Walidacja formatu sentymentu
        df = df[df["sentiment"].isin(["positive", "negative"])]

        # 3. Odrzucenie zbyt krótkich recenzji
        df = df[df["review"].str.len() >= self.min_review_length]

        print(f"Odrzucono {initial_len - len(df)} niepoprawnych wierszy.")
        print(f"Rozmiar po walidacji: {len(df)}")

        return df
