# API

The routes of the web server in `api.py`. Start it as [CONTRIBUTING](../.github/CONTRIBUTING.md) describes. Back to the [README](../README.md).

| Method | Path | Job |
|--------|------|-----|
| GET | `/` | Serves the frontend |
| GET | `/api/health` | System stats: chunk count, embedding dimension, index size |
| GET | `/api/chunks` | All chunks with embedding previews (first 8 dimensions) |
| GET | `/api/knowledge` | The raw knowledge text |
| POST | `/api/knowledge` | Replaces the knowledge text and rebuilds the whole index |
| POST | `/api/query` | Runs the full pipeline: returns the answer, the timing of each step and the intermediate outputs |

`POST /api/query` takes `question` and an optional `top_k`, which defaults to 2.
