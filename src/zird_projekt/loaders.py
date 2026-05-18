import os
import time
import requests
import pandas as pd


class DataLoader:
    """Klasa bazowa dla ładowania danych."""

    def load(self) -> pd.DataFrame:
        raise NotImplementedError("Subclasses should implement this method.")


class OMDbLoader(DataLoader):
    """Odpowiada za pobieranie metadanych o filmach z API OMDb."""

    def __init__(self, api_key: str, num_movies: int = 100):
        self.api_key = api_key
        self.num_movies = num_movies
        self.movie_titles = [
            "The Shawshank Redemption",
            "The Godfather",
            "The Dark Knight",
            "12 Angry Men",
            "Schindler's List",
            "The Lord of the Rings: The Return of the King",
            "Pulp Fiction",
            "The Lord of the Rings: The Fellowship of the Ring",
            "The Good, the Bad and the Ugly",
            "Forrest Gump",
            "Fight Club",
            "The Lord of the Rings: The Two Towers",
            "Inception",
            "Star Wars: Episode V - The Empire Strikes Back",
            "The Matrix",
            "Goodfellas",
            "One Flew Over the Cuckoo's Nest",
            "Se7en",
            "Seven Samurai",
            "It's a Wonderful Life",
            "The Silence of the Lambs",
            "City of God",
            "Saving Private Ryan",
            "Life Is Beautiful",
            "The Green Mile",
            "Interstellar",
            "Star Wars: Episode IV - A New Hope",
            "Terminator 2: Judgment Day",
            "Back to the Future",
            "Spirited Away",
            "Psycho",
            "The Pianist",
            "Léon: The Professional",
            "Parasite",
            "The Lion King",
            "Gladiator",
            "American History X",
            "The Departed",
            "The Usual Suspects",
            "The Prestige",
            "Whiplash",
            "Casablanca",
            "Grave of the Fireflies",
            "Harakiri",
            "Intouchables",
            "Modern Times",
            "Once Upon a Time in the West",
            "Cinema Paradiso",
            "Rear Window",
            "Alien",
            "City Lights",
            "Apocalypse Now",
            "Memento",
            "Django Unchained",
            "Indiana Jones and the Raiders of the Lost Ark",
            "WALL·E",
            "The Lives of Others",
            "Sunset Blvd.",
            "Paths of Glory",
            "The Shining",
            "The Great Dictator",
            "Witness for the Prosecution",
            "Avengers: Infinity War",
            "Aliens",
            "American Beauty",
            "The Dark Knight Rises",
            "Dr. Strangelove",
            "Spider-Man: Into the Spider-Verse",
            "Joker",
            "Oldboy",
            "Braveheart",
            "Amadeus",
            "Toy Story",
            "Coco",
            "The Boat",
            "Inglourious Basterds",
            "Princess Mononoke",
            "Avengers: Endgame",
            "Once Upon a Time in America",
            "Good Will Hunting",
            "Requiem for a Dream",
            "Toy Story 3",
            "Your Name.",
            "Singin' in the Rain",
            "3 Idiots",
            "Star Wars: Episode VI - Return of the Jedi",
            "2001: A Space Odyssey",
            "High and Low",
            "Capernaum",
            "The Hunt",
            "Come and See",
            "Reservoir Dogs",
            "Children of Heaven",
            "The Apartment",
            "Double Indemnity",
            "A Clockwork Orange",
            "To Kill a Mockingbird",
            "Full Metal Jacket",
            "Dangal",
            "Up",
            "Heat",
        ]

    def load(self) -> pd.DataFrame:
        if not self.api_key:
            print(
                "UWAGA: Brak klucza OMDb API. Pomijam pobieranie metadanych o filmach z OMDb."
            )
            return pd.DataFrame(columns=["review", "sentiment", "source"])

        data = []
        print(f"Pobieranie danych z OMDb API (klucz: {self.api_key[:3]}***)...")
        for title in self.movie_titles[: self.num_movies]:
            url = f"http://www.omdbapi.com/?t={title}&apikey={self.api_key}&plot=full"
            try:
                response = requests.get(url)
                if response.status_code == 200:
                    result = response.json()
                    if result.get("Response") == "True":
                        data.append(
                            {
                                "title": result.get("Title"),
                                "year": result.get("Year"),
                                "genre": result.get("Genre"),
                                "rating": result.get("imdbRating"),
                                "plot": result.get("Plot"),
                            }
                        )
                time.sleep(0.05)  # Opóźnienie aby nie przekroczyć limitów API
            except Exception as e:
                print(f"Błąd podczas pobierania {title}: {e}")

        df_omdb = pd.DataFrame(data)
        print(f"Pobrano metadane dla {len(df_omdb)} filmów z OMDb.")

        if not df_omdb.empty:
            df_omdb["review"] = df_omdb["plot"]
            df_omdb["rating"] = pd.to_numeric(df_omdb["rating"], errors="coerce")
            df_omdb["sentiment"] = df_omdb["rating"].apply(
                lambda x: "positive" if x >= 6.0 else "negative"
            )
            df_omdb["source"] = "omdb"
            return df_omdb[["review", "sentiment", "source"]]

        return pd.DataFrame(columns=["review", "sentiment", "source"])


class KaggleLoader(DataLoader):
    """Odpowiada za wczytywanie datasetu Kaggle z lokalnego pliku CSV."""

    def __init__(self, filepath: str):
        self.filepath = filepath

    def load(self) -> pd.DataFrame:
        if os.path.exists(self.filepath):
            print(f"Ładowanie datasetu z pliku: {self.filepath}...")
            df_kaggle = pd.read_csv(self.filepath)
            df_kaggle["source"] = "kaggle"
            return df_kaggle[["review", "sentiment", "source"]]
        else:
            print(f"UWAGA: Plik {self.filepath} nie istnieje.")
            print(
                "Pobierz dataset IMDB 50k z Kaggle: `kaggle datasets download -d lakshmi25npathi/imdb-dataset-of-50k-movie-reviews`"
            )
            print("Rozpakuj i podaj właściwą ścieżkę parametrem --kaggle_csv")
            return pd.DataFrame(columns=["review", "sentiment", "source"])
