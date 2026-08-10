# ArXivFlow API

FastAPI backend for the ArXivFlow client. Serves paper **listings** and **SPECTER2 embedding
neighbours** over the indexed arXiv NLP corpus.

It reads — but never writes — the artifacts produced by sibling packages:

| Artifact                                  | Produced by | Used for                                  |
| ----------------------------------------- | ----------- | ----------------------------------------- |
| `data/raw_dataset_enriched_cleaned.jsonl` | `crucible`  | Paper listing, detail, references         |
| `data/embeddings/` (ChromaDB)             | `papervec`  | Nearest-neighbour similarity, topic tags  |
| `data/embeddings/atlas.json`              | `api:atlas` | 2D atlas coordinates + cluster legend     |

> There is **no recommender** yet (PLAN.md WP8). "Similar papers" is pure cosine similarity from the
> SPECTER2 proximity embeddings — no hybrid/popularity scoring is layered on top.

## Endpoints

| Method | Path                              | Description                                            |
| ------ | --------------------------------- | ------------------------------------------------------ |
| `GET`  | `/api/health`                     | Liveness + data readiness                              |
| `GET`  | `/api/categories`                 | Embedding clusters (legend; needs the atlas build)     |
| `GET`  | `/api/papers`                     | Listing — `sort`, `year_from/to`, `cluster_id`, `q`, paging |
| `GET`  | `/api/papers/{id}`                | Paper detail — references + canonical topics           |
| `GET`  | `/api/papers/{id}/neighbors?k=`   | Top-k cosine nearest neighbours                        |
| `GET`  | `/api/atlas`                      | All papers projected to 2D + cluster legend            |

Interactive docs at `/docs` once running.

## Develop

```bash
moon run api:sync            # create .venv, install deps
cp apps/api/.env.example apps/api/.env
moon run api:atlas           # one-off: precompute the 2D atlas projection
moon run api:dev             # FastAPI on http://localhost:8000 (autoreload)
```

The atlas step needs `umap-learn` + `scikit-learn` (dev-group deps); the served runtime does not, so
they stay out of the Docker image (mirrors `crucible`'s streamlit workaround).

## Configuration

All paths are workspace-root-relative; see [`.env.example`](.env.example).
