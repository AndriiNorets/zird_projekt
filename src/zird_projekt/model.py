"""Część B — trening i ewaluacja modeli analizy sentymentu.

Skrypt wczytuje przetworzony dataset (`reviews_processed.parquet`) dostarczony
przez część A, buduje trzy reprezentacje wektorowe tekstu (Bag of Words,
TF-IDF, BERT embeddings), trenuje na każdej z nich regresję logistyczną,
porównuje wyniki i analizuje istotność cech.

Uruchomienie:
    python -m zird_projekt.model --data reviews_processed.parquet
"""

import os
import argparse

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sentence_transformers import SentenceTransformer

RANDOM_STATE = 42
POS_LABEL = "positive"


def load_data(path: str, text_col: str = "review_clean") -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Nie znaleziono pliku {path}. Uruchom najpierw pipeline części A "
            "(zird-projekt), aby wygenerować reviews_processed.parquet."
        )

    df = pd.read_parquet(path)
    print(f"Wczytano {len(df)} rekordów z pliku: {path}")

    df = df.dropna(subset=[text_col, "sentiment"])
    df[text_col] = df[text_col].astype(str).str.strip()
    df = df[df[text_col].str.len() > 0]
    print(f"Po odrzuceniu pustych tekstów pozostało: {len(df)} rekordów")

    return df


def split_data(df: pd.DataFrame, test_size: float, text_col: str = "review_clean"):
    X = df[text_col].tolist()
    y = df["sentiment"].tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(
        f"Podział train/test: {len(X_train)} / {len(X_test)} "
        f"({int((1 - test_size) * 100)}/{int(test_size * 100)})"
    )
    return X_train, X_test, y_train, y_test


def build_bow(X_train, X_test):
    vectorizer = CountVectorizer(min_df=5)
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)
    return Xtr, Xte, vectorizer


def build_tfidf(X_train, X_test):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=5)
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)
    return Xtr, Xte, vectorizer


def build_bert(X_train, X_test):

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")
    print("Kodowanie zbioru treningowego (BERT embeddings)...")
    Xtr = model.encode(X_train, batch_size=64, show_progress_bar=True)

    print("Kodowanie zbioru testowego (BERT embeddings)...")
    Xte = model.encode(X_test, batch_size=64, show_progress_bar=True)
    return Xtr, Xte, None


def train_and_evaluate(name, Xtr, Xte, y_train, y_test):
    print(f"\n[{name}] trening regresji logistycznej...")
    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    clf.fit(Xtr, y_train)
    y_pred = clf.predict(Xte)

    metrics = {
        "representacja": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label=POS_LABEL),
        "recall": recall_score(y_test, y_pred, pos_label=POS_LABEL),
        "f1": f1_score(y_test, y_pred, pos_label=POS_LABEL),
    }
    return clf, metrics


def extract_top_features(clf, vectorizer, top_n: int = 20) -> pd.DataFrame:

    assert clf.classes_[1] == POS_LABEL, "Nieoczekiwana kolejność klas"

    feature_names = vectorizer.get_feature_names_out()
    coefs = clf.coef_[0]
    ranking = pd.DataFrame({"feature": feature_names, "coef": coefs})
    ranking = ranking.sort_values("coef", ascending=False)

    top_pos = ranking.head(top_n).reset_index(drop=True)
    top_neg = ranking.tail(top_n).iloc[::-1].reset_index(drop=True)

    return pd.DataFrame(
        {
            "pozytywne": top_pos["feature"].values,
            "pozytywne_coef": top_pos["coef"].round(4).values,
            "negatywne": top_neg["feature"].values,
            "negatywne_coef": top_neg["coef"].round(4).values,
        }
    )


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for v in row:
            cells.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def build_report(comparison: pd.DataFrame, top_features: pd.DataFrame) -> str:
    """Składa raport w formacie Markdown."""
    lines = [
        "# Raport — Analiza sentymentu",
        "",
        "## Porównanie reprezentacji wektorowych",
        "",
        _df_to_markdown(comparison),
        "",
        "## Analiza istotności cech (model TF-IDF)",
        "",
        "Top 20 słów/bigramów wskazujących na sentyment pozytywny i negatywny "
        "(współczynniki regresji logistycznej).",
        "",
        _df_to_markdown(top_features),
        "",
    ]
    return "\n".join(lines)


def main(args_list=None):
    parser = argparse.ArgumentParser(
        description="Trening i ewaluacja modeli analizy sentymentu recenzji"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="reviews_processed.parquet",
        help="Ścieżka do przetworzonego datasetu Parquet (z części A)",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Udział zbioru testowego (domyślnie 0.2 = podział 80/20)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Katalog na pliki wynikowe (metryki, cechy, raport)",
    )

    # Dla testu
    parser.add_argument(
        "--skip_bert",
        action="store_true",
        help="Pomiń reprezentację BERT (szybsze iteracje / brak GPU)",
    )
    args = parser.parse_args(args_list)

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_data(args.data)
    X_train, X_test, y_train, y_test = split_data(df, args.test_size)

    results = []
    tfidf_clf = None
    tfidf_vectorizer = None

    print("\nBudowa reprezentacji: Bag of Words...")
    Xtr, Xte, _ = build_bow(X_train, X_test)
    _, m = train_and_evaluate("Bag of Words", Xtr, Xte, y_train, y_test)
    results.append(m)

    print("\nBudowa reprezentacji: TF-IDF (unigramy + bigramy)...")
    Xtr, Xte, tfidf_vectorizer = build_tfidf(X_train, X_test)
    tfidf_clf, m = train_and_evaluate("TF-IDF (1,2)", Xtr, Xte, y_train, y_test)
    results.append(m)

    if not args.skip_bert:
        print("\nBudowa reprezentacji: BERT embeddings (all-MiniLM-L6-v2)...")
        Xtr, Xte, _ = build_bert(X_train, X_test)
        _, m = train_and_evaluate("BERT (MiniLM)", Xtr, Xte, y_train, y_test)
        results.append(m)
    else:
        print("\nPominięto reprezentację BERT (--skip_bert).")

    comparison = pd.DataFrame(results)[
        ["representacja", "accuracy", "precision", "recall", "f1"]
    ]

    # Analiza istotności cech na modelu TF-IDF
    top_features = extract_top_features(tfidf_clf, tfidf_vectorizer)

    print("\n" + "=" * 60)
    print(" PORÓWNANIE REPREZENTACJI (Logistic Regression)")
    print("=" * 60)
    print(comparison.to_string(index=False, float_format="%.4f"))
    print("\n" + "=" * 60)
    print(" TOP 20 CECH — model TF-IDF")
    print("=" * 60)
    print(top_features.to_string(index=False))
    print("=" * 60 + "\n")

    metrics_path = os.path.join(args.output_dir, "metrics.csv")
    features_path = os.path.join(args.output_dir, "top_features.csv")
    report_path = os.path.join(args.output_dir, "report.md")

    comparison.to_csv(metrics_path, index=False)
    top_features.to_csv(features_path, index=False)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(build_report(comparison, top_features))

    print(f"Zapisano metryki do:  {metrics_path}")
    print(f"Zapisano cechy do:    {features_path}")
    print(f"Zapisano raport do:   {report_path}")


if __name__ == "__main__":
    main()
