<h1 align="center">🔎 RAG System From Scratch</h1>

<p align="center"><b>Answers questions from your own text file, and refuses when the answer is missing.</b></p>

<p align="center"><a href="https://github.com/03shraddha/rag-project"><img alt="GitHub stars" src="https://img.shields.io/github/stars/03shraddha/rag-project?logo=github&label=stars"></a> <a href="https://huggingface.co"><img alt="works with Hugging Face" src="https://img.shields.io/badge/works_with-Hugging_Face-1e1b4b?logo=huggingface&logoColor=white"></a></p>

## Features

A complete implementation of a Retrieval-Augmented Generation (RAG) system built from scratch using Python. This project demonstrates how to solve the hallucination problem in Large Language Models by grounding them with custom knowledge.

<p align="center">📄<br><b>Query your own text</b><br>Query your own documents and data</p>

<p align="center">🎯<br><b>Grounded answers</b><br>Model only uses your provided context</p>

<p align="center">🚫<br><b>No made-up answers</b><br>Model refuses to answer when information isn't available</p>

<p align="center">🔒<br><b>Private by default</b><br>All processing happens on your machine</p>

<p align="center">🆓<br><b>Free to run</b><br>Uses free models and libraries</p>

<p align="center">🔄<br><b>Always up to date</b><br>Just update the text file and re-run</p>

<p align="center">🖥️<br><b>See every step</b><br>The web page shows the chunks, each step of the pipeline and its timing.</p>

## In action

Query: "What is the WFH policy?"<br>
Answer: "All employees are eligible for a hybrid WFH schedule"

Query: "What is the company's dental plan?" (not in knowledge base)<br>
Answer: "I don't have that information." ✓ No hallucination!

The answers come from [my_knowledge.txt](my_knowledge.txt).

## Technology Stack

- **transformers** (Hugging Face): Free LLM (FLAN-T5-small)
- **sentence-transformers**: Embedding model (all-MiniLM-L6-v2)
- **faiss-cpu**: Facebook AI's vector search library
- **langchain**: Smart text chunking

## How the pipeline works

### 1. Text Chunking
The knowledge base is split into overlapping chunks to maintain context:
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=20
)
```

### 2. Embeddings
Each chunk is converted to a 384-dimensional vector using sentence-transformers:
```python
model = SentenceTransformer('all-MiniLM-L6-v2')
chunk_embeddings = model.encode(chunks)
```

### 3. Vector Store
FAISS indexes the embeddings for fast similarity search:
```python
index = faiss.IndexFlatL2(d)
index.add(chunk_embeddings)
```

### 4. Retrieval & Generation
When you ask a question:
- Your query is embedded
- Top-k similar chunks are retrieved
- Context is added to the prompt
- FLAN-T5 generates the answer

## Fit

Use it when:

- you want answers about your own documents and data.
- you want to see how a RAG system works, end to end.

Look elsewhere when:

- you need the fluency of a large model: it answers with FLAN-T5-small, a small free model.
- your knowledge sits in many files: it reads one text file.
- you work offline on a first run: it fetches two Hugging Face models unless they are already on your machine.

Install the python packages, put your text in the knowledge file, and run it, as [CONTRIBUTING](.github/CONTRIBUTING.md) describes.

## How it compares

| | [03shraddha/rag-project](https://github.com/03shraddha/rag-project) | [pguso/rag-from-scratch](https://github.com/pguso/rag-from-scratch) |
|---|---|---|
| Form | Script, web app | Examples |
| Language | Python | JavaScript |
| Cloud API | None | None |

## Security and limits

No credential. Everything runs on your machine, and a local FLAN-T5 model writes the answer.

- ❌ sends your documents anywhere
- ❌ calls a paid API
- ❌ updates itself

By default it retrieves the two closest chunks for each question.
