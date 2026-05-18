import pandas as pd
import pyarrow as pa
from .loaders import KaggleLoader, OMDbLoader
from .validator import DataValidator
from .preprocessor import TextPreprocessor
from .storage import ParquetStorage


class DataPipeline:
    """Orkiestrator scalający cały proces w jeden potok wywołań."""

    def __init__(self, omdb_key: str, kaggle_csv: str):
        self.omdb_loader = OMDbLoader(api_key=omdb_key)
        self.kaggle_loader = KaggleLoader(filepath=kaggle_csv)
        self.validator = DataValidator(min_review_length=20)
        self.preprocessor = TextPreprocessor()

        # Inicjalizacja schematów PyArrow dla Parquet
        raw_schema = pa.schema(
            [
                ("review", pa.string()),
                ("sentiment", pa.string()),
                ("source", pa.string()),
            ]
        )
        self.raw_storage = ParquetStorage(schema=raw_schema)

        processed_schema = pa.schema(
            [
                ("review_clean", pa.string()),
                ("sentiment", pa.string()),
                ("source", pa.string()),
            ]
        )
        self.processed_storage = ParquetStorage(schema=processed_schema)

    def run(self):
        """Uruchamia pełny proces ETL pipeline'u."""
        # 1 i 2. Pobranie danych
        df_omdb = self.omdb_loader.load()
        df_kaggle = self.kaggle_loader.load()

        # 3. Łączenie w DataFrame
        df_combined = pd.concat([df_omdb, df_kaggle], ignore_index=True)
        if df_combined.empty:
            print("Brak danych w pipeline. Zakończenie skryptu.")
            return

        # 4. Walidacja
        df_validated = self.validator.validate(df_combined)

        # 5. Zapis surowych zwalidowanych danych (wymuszony typ string w parquecie)
        self.raw_storage.save(df_validated, "reviews_raw_validated.parquet")

        # 6. Preprocessing języka naturalnego
        df_processed = self.preprocessor.process_dataframe(df_validated)
        df_final = df_processed[["review_clean", "sentiment", "source"]]

        # 7. Finalny zapis do Parquet
        self.processed_storage.save(df_final, "reviews_processed.parquet")

        # 8. Deliverables
        self.generate_report(df_final)

    def generate_report(self, df: pd.DataFrame):
        """Generuje podsumowanie wyników w konsoli."""
        print("\n" + "=" * 50)
        print(" RAPORT KOŃCOWY")
        print("=" * 50)
        print(f"Całkowita liczba rekordów: {len(df)}")
        print("-" * 50)
        print("Źródła rekordów:")
        print(df["source"].value_counts().to_string())
        print("-" * 50)
        print("Rozkład klas (sentiment):")
        print(df["sentiment"].value_counts().to_string())
        print("-" * 50)
        print("Rozkład klas z podziałem na źródła:")
        print(df.groupby("source")["sentiment"].value_counts().to_string())
        print("=" * 50 + "\n")
