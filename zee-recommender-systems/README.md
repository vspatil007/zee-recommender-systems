# Zee Movie Recommender System

A collaborative-filtering movie recommendation project based on the supplied `Zee_Recommender_Systems.ipynb`. It includes data preparation, EDA, item-based Pearson correlation, cosine similarity with K-Nearest Neighbors, SVD matrix factorization, RMSE/MAPE evaluation, movie embeddings and a Streamlit demo.

## Project structure

```text
zee-recommender-systems/
├── app.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
├── .dockerignore
├── .gitignore
├── data/
│   └── raw/                 # Put the three .dat files here (not committed)
├── notebooks/
│   └── Zee_Recommender_Systems.ipynb
├── reports/
└── src/
    ├── __init__.py
    ├── data_loader.py
    └── recommender.py
```

## Dataset setup

The notebook expects three MovieLens-style `::` separated files:

- `zee-users.dat` — `UserID, Gender, Age, Occupation, Zip-code`
- `zee-movies.dat` — `MovieID, Title, Genres`
- `zee-ratings.dat` — `UserID, MovieID, Rating, Timestamp`

Create `data/raw/` and place the files there. The dataset is not bundled in this repository; obtain it from the source/course that provided the project and follow its terms of use. Do not commit restricted or personal data to a public GitHub repository.

The loader supports files with or without a header row. For a different dataset location, set `DATA_DIR`.

## Run locally

Python 3.10 or 3.11 is recommended.

```bash
git clone https://github.com/<your-username>/zee-recommender-systems.git
cd zee-recommender-systems

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open the local Streamlit URL printed in the terminal (normally `http://localhost:8501`).

## Run with Docker

Make sure Docker Desktop (Windows/macOS) or Docker Engine + Compose (Linux) is running, and that the three `.dat` files exist in `data/raw/`.

### Option 1: Docker Compose (recommended)

```bash
docker compose up --build
```

Open `http://localhost:8501`.

Stop the service:

```bash
docker compose down
```

### Option 2: Docker CLI

```bash
docker build -t zee-recommender .
docker run --rm -p 8501:8501 \
  -v "${PWD}/data:/app/data" \
  -e DATA_DIR=/app/data/raw \
  zee-recommender
```

On Windows PowerShell, `${PWD}` is supported in the command above. If using Command Prompt, replace the volume path with an absolute Windows path in Docker's `-v` argument.

## Methods implemented

| Method | Purpose |
|---|---|
| Item-based Pearson correlation | Finds movies with correlated rating patterns |
| Cosine similarity + KNN | Finds nearest movies by rating-vector direction |
| SVD matrix factorization | Learns lower-dimensional user/movie latent factors |
| User-based Pearson correlation | Finds users with similar rating patterns |
| PCA | Projects learned movie embeddings into two dimensions |
| RMSE and MAPE | Reports reconstruction error on observed ratings |

## Important evaluation note

The original notebook computes its SVD metrics on the same observed ratings used to build the matrix. Those are **training/in-sample reconstruction metrics**, not a reliable estimate of performance on unseen ratings. For a defensible model comparison, split observed interactions into train/test sets and evaluate only on held-out ratings. MAPE can also be hard to interpret for ordinal rating scales; include MAE/RMSE and ranking metrics such as Precision@K or Recall@K where appropriate.

The original notebook's answer-key cell includes illustrative/mock values for RMSE and MAPE. Do not report those as measured results. Run the model on the actual dataset and report the values produced by the evaluation code, clearly labelling the evaluation protocol.

## Notebook

The original notebook is retained under `notebooks/` as the project walkthrough and reference. The Streamlit application uses the modular implementation in `src/`.

## GitHub upload

```bash
git init
git add .
git commit -m "Initial commit: Zee movie recommender with Docker"
git branch -M main
git remote add origin https://github.com/<your-username>/zee-recommender-systems.git
git push -u origin main
```

Before pushing, confirm that `data/raw/` contains no dataset files and that no secrets or private information are staged:

```bash
git status
git check-ignore -v data/raw/zee-ratings.dat
```

## Future improvements

- Add a reproducible train/test split and cross-validation.
- Add precision@K, recall@K and NDCG@K.
- Add user/item cold-start handling and popularity fallback.
- Persist fitted model artifacts for faster application startup.
- Add unit tests and GitHub Actions CI.
