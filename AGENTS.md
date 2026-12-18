# Agent notes

A from-scratch RAG system in Python. It chunks `my_knowledge.txt`, embeds the chunks, indexes them, retrieves the closest two for a question and asks FLAN-T5-small to answer from them.

- Read [CONTRIBUTING](.github/CONTRIBUTING.md) before you change code. It holds the install, run and structure notes.
- The README holds the technology stack and the pipeline steps. Read `docs/` for the web server routes and the RAG primer.
- Read `CLAUDE.md` for the architecture notes that were already in the repository.
- Run `python rag_system.py` to check a change. The repository has no tests.
- Keep every model local. Do not add a cloud API.
- Keep the refusal line in the prompt: "I don't have that information."
- Keep the README for people. Commands and structure go to CONTRIBUTING and docs.
