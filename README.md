# Semantic File Search with Flask

This project provides a local semantic search web app to find files on your computer and display their full file paths in a browser.

## Features

- Indexes text files from a target directory (default: your home folder).
- Uses TF-IDF + cosine similarity for semantic-like query matching.
- Shows matching file location, similarity score, and a content snippet.
- Runs locally with Flask.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Use your home directory by default:

```bash
python app.py
```

Or set a specific directory to index:

```bash
SEARCH_ROOT=/path/to/your/files python app.py
```

Then open `http://localhost:5000` in your browser.

## Notes

- This app only indexes files it can read and skips likely binary files.
- Very large files are ignored (default limit: 2 MB per file).
- For stronger semantic quality, you can later swap TF-IDF for embedding models.
