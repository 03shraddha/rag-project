# Contributing

Back to the [README](../README.md).

## Technology stack

The [README](../README.md#technology-stack) lists the technology stack.

## Installation

```bash
pip install transformers sentence-transformers faiss-cpu langchain langchain-text-splitters
```

The repository also holds a `requirements.txt` with the same packages plus `numpy`, `fastapi` and `uvicorn[standard]`.

## Usage

1. Add your knowledge to `my_knowledge.txt`
2. Run the RAG system:

```bash
python rag_system.py
```

To run the web page instead, from the repository root:

```bash
uvicorn api:app --reload
```

Then open `http://localhost:8000`.

## How the pieces fit

The command line script and the web server run the same four steps: embed, retrieve, augment, generate. They do not import each other. The pipeline steps are in [the README](../README.md#how-the-pipeline-works) and the routes are on [the API page](../docs/api.md).

| File | Job |
|------|-----|
| `rag_system.py` | Command line script. Runs the pipeline once and prints test queries |
| `api.py` | FastAPI server. Builds the index at startup and rebuilds it when the knowledge is updated |
| `static/index.html` | One-file frontend: knowledge editor, chunk cards, query box, step-by-step results |
| `my_knowledge.txt` | The knowledge base |

## Project structure

```
rag-project/
├── my_knowledge.txt      # Your custom knowledge base
├── rag_system.py         # Main RAG implementation
├── api.py                # Web server
├── static/index.html     # Web page
├── requirements.txt
├── CLAUDE.md
├── .gitignore
└── README.md
```

## Customization

- **Change the knowledge base**: Edit `my_knowledge.txt`
- **Adjust chunk size**: Modify `chunk_size` parameter
- **Retrieve more context**: Increase `k` value in search
- **Use different models**: Swap embedding or generation models

## Order of work

1. Change the code or `my_knowledge.txt`.
2. Run `python rag_system.py` or start the web server.
3. Check the answers for a question that is in the knowledge base and one that is not.

The repository has no tests, linter or build step.

## Acknowledgments

Built following best practices for production RAG systems using free, open-source tools.
