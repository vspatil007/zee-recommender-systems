from pathlib import Path
import pandas as pd

USERS_COLUMNS = ["UserID", "Gender", "Age", "Occupation", "Zip-code"]
RATINGS_COLUMNS = ["UserID", "MovieID", "Rating", "Timestamp"]
MOVIES_COLUMNS = ["MovieID", "Title", "Genres"]

def _read_dat(path: Path, columns: list[str], encoding: str = "utf-8"):
    """Read :: delimited files, detecting an optional header row."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path.name}. Place the three dataset files in data/raw/ "
            "or configure DATA_DIR."
        )
    try:
        with path.open("r", encoding=encoding, errors="replace") as handle:
            first_line = handle.readline().lower()
        has_header = any(name.lower() in first_line for name in columns)
        return pd.read_csv(
            path, sep="::", engine="python", names=columns,
            encoding=encoding, skiprows=1 if has_header else 0
        )
    except UnicodeDecodeError:
        return _read_dat(path, columns, "latin-1")

def load_datasets(data_dir="data/raw"):
    data_dir = Path(data_dir)
    users = _read_dat(data_dir / "zee-users.dat", USERS_COLUMNS)
    ratings = _read_dat(data_dir / "zee-ratings.dat", RATINGS_COLUMNS)
    movies = _read_dat(data_dir / "zee-movies.dat", MOVIES_COLUMNS, "latin-1")

    for col in ["UserID", "Age", "Occupation"]:
        users[col] = pd.to_numeric(users[col], errors="coerce")
    for col in ["UserID", "MovieID", "Rating", "Timestamp"]:
        ratings[col] = pd.to_numeric(ratings[col], errors="coerce")
    movies["MovieID"] = pd.to_numeric(movies["MovieID"], errors="coerce")

    users = users.dropna(subset=["UserID"])
    ratings = ratings.dropna(subset=["UserID", "MovieID", "Rating"])
    movies = movies.dropna(subset=["MovieID", "Title"])
    ratings["Timestamp"] = pd.to_datetime(ratings["Timestamp"], unit="s", errors="coerce")

    consolidated = (ratings.merge(users, on="UserID", how="inner")
                    .merge(movies, on="MovieID", how="inner"))
    consolidated["Release_Year"] = pd.to_numeric(
        consolidated["Title"].str.extract(r"\((\d{4})\)")[0], errors="coerce"
    )
    consolidated["Decade"] = (consolidated["Release_Year"] // 10) * 10
    return users, movies, ratings, consolidated
