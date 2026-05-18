import os
import argparse
from dotenv import load_dotenv
from .pipeline import DataPipeline


def main():
    # Ładowanie zmiennych z pliku .env do środowiska
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Pipeline przetwarzania danych z recenzjami filmów"
    )
    # Domyślna wartość to teraz zmienna środowiskowa z .env, ale nadal można ją nadpisać flagą --omdb_key
    parser.add_argument(
        "--omdb_key",
        type=str,
        default=os.getenv("OMDB_API_KEY", ""),
        help="Twój klucz do OMDb API",
    )
    parser.add_argument(
        "--kaggle_csv",
        type=str,
        default="IMDB Dataset.csv",
        help="Ścieżka do datasetu IMDB z Kaggle (CSV)",
    )

    args = parser.parse_args()

    # Inicjalizacja oraz uruchomienie orkiestratora
    pipeline = DataPipeline(omdb_key=args.omdb_key, kaggle_csv=args.kaggle_csv)
    pipeline.run()


if __name__ == "__main__":
    main()
