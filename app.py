from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class IndexedFile:
    path: str
    content: str


class SemanticFileSearch:
    def __init__(self, root_dir: str, max_file_size_mb: int = 2) -> None:
        self.root_dir = Path(root_dir).expanduser().resolve()
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024
        self.files: List[IndexedFile] = []
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.file_vectors = None

    def build_index(self) -> int:
        self.files.clear()
        text_documents: List[str] = []

        for file_path in self._iter_text_files():
            content = self._read_text_file(file_path)
            if not content:
                continue
            self.files.append(IndexedFile(path=str(file_path), content=content))
            text_documents.append(content)

        if not text_documents:
            self.file_vectors = None
            return 0

        self.file_vectors = self.vectorizer.fit_transform(text_documents)
        return len(self.files)

    def search(self, query: str, top_k: int = 10) -> List[dict]:
        if not query.strip() or not self.files or self.file_vectors is None:
            return []

        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.file_vectors).flatten()
        top_indices = scores.argsort()[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score <= 0:
                continue
            file = self.files[idx]
            snippet = self._build_snippet(file.content, query)
            results.append(
                {
                    "path": file.path,
                    "score": round(score, 4),
                    "snippet": snippet,
                }
            )
        return results

    def _iter_text_files(self):
        ignored_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv"}
        for root, dirs, files in os.walk(self.root_dir):
            dirs[:] = [d for d in dirs if d not in ignored_dirs]
            for file_name in files:
                full_path = Path(root) / file_name
                if full_path.stat().st_size > self.max_file_size_bytes:
                    continue
                if self._is_probably_text(full_path):
                    yield full_path

    def _is_probably_text(self, file_path: Path) -> bool:
        try:
            with file_path.open("rb") as f:
                chunk = f.read(2048)
                if b"\x00" in chunk:
                    return False
            return True
        except OSError:
            return False

    def _read_text_file(self, file_path: Path) -> str:
        encodings = ("utf-8", "latin-1")
        for encoding in encodings:
            try:
                with file_path.open("r", encoding=encoding, errors="ignore") as f:
                    return f.read()
            except OSError:
                continue
        return ""

    def _build_snippet(self, content: str, query: str, width: int = 220) -> str:
        lowered = content.lower()
        q = query.lower().strip()
        position = lowered.find(q)
        if position == -1:
            return content[:width].replace("\n", " ").strip()
        start = max(position - 60, 0)
        end = min(position + len(q) + 140, len(content))
        return content[start:end].replace("\n", " ").strip()


app = Flask(__name__)
search_engine: SemanticFileSearch | None = None


@app.route("/", methods=["GET", "POST"])
def index():
    query = ""
    results = []
    indexed_count = 0
    if search_engine is not None:
        indexed_count = len(search_engine.files)

    if request.method == "POST":
        query = request.form.get("query", "")
        if search_engine is not None:
            results = search_engine.search(query)

    return render_template("index.html", query=query, results=results, indexed_count=indexed_count)


if __name__ == "__main__":
    target_dir = os.getenv("SEARCH_ROOT", str(Path.home()))
    search_engine = SemanticFileSearch(target_dir)
    indexed = search_engine.build_index()
    print(f"Indexed {indexed} files from {target_dir}")
    app.run(debug=True, host="0.0.0.0", port=5000)
