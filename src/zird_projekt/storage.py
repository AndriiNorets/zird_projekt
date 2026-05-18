import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


class Storage:
    """Klasa bazowa dla warstw abstrakcji zapisu danych."""

    def save(self, df: pd.DataFrame, filename: str):
        raise NotImplementedError("Subclasses should implement this method.")


class ParquetStorage(Storage):
    """Zapisuje dane do formatu Parquet uwzględniając wymuszony schemat pyarrow."""

    def __init__(self, schema: pa.Schema):
        self.schema = schema

    def save(self, df: pd.DataFrame, filename: str):
        table = pa.Table.from_pandas(df, schema=self.schema)
        pq.write_table(table, filename)
        print(f"Zapisano wyeskportowany dataset (Parquet) do: {filename}")
