# Phase 17 — Local knowledge base (RAG)

Install this update into the existing Phase 16 Conversation Assistant project.
No changes to `.env`, existing prompt, audio capture, Deepgram alignment, or
resume/JD handling are required.

## Windows CMD installation

Stop the app (Ctrl+C), enter the project folder and activate its existing venv.

```cmd
copy app\core\llm_service.py app\core\llm_service.py.phase16.bak
copy app\core\orchestrator.py app\core\orchestrator.py.phase16.bak
copy app\core\live_session.py app\core\live_session.py.phase16.bak
copy streamlit_app.py streamlit_app.py.phase16.bak
tar -xf "%USERPROFILE%\Downloads\phase17_rag.zip" -C .
python -m tests.test_knowledge_index
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

The default local BM25 keyword index uses no new dependency.

## Optional hybrid semantic retrieval

In the activated venv, after the default mode works:

```cmd
python -m pip install fastembed
```

Restart Streamlit, enable semantic search in Knowledge base (RAG), and build the
index. FastEmbed uses BAAI/bge-small-en-v1.5 locally and downloads model weights
at setup if necessary. It requires disk space, memory, and network access at
first build. If installation or download fails, turn semantic search off.
The update does not require a vector database or remote embedding service.
The semantic backend has not been tested with the real model on Windows;
offline tests simulate the embedding interface.

## Use the knowledge base

1. Before starting a session, open Knowledge base (RAG) in the sidebar.
2. Upload permitted PDF, DOCX, or TXT documents, or paste knowledge notes.
   Use at most eight sources (including pasted notes), 5 MB each, and 240,000
   extracted characters total. Existing extractor limits apply. Scanned PDF
   files without a text layer are unsupported.
3. Click Build knowledge index. Any changed document invalidates the index.
4. Review the documents and confirm permission to process the audio and reference
   text. Start a mock interview or other authorized conversation.
5. Ask a question, by microphone or typed input. Open Retrieved references to
   see which passages went to the model. This is not proof the answer correctly
   cites or uses those passages.
6. Stop and remove uploaded files/pasted notes to clear the active index. Old
   answers remain in the current session history until a new session starts.

For an isolated test, paste this fictional example into Knowledge notes:
"The fictional Orchid test project uses PostgreSQL for metadata. Its Redis cache
TTL is 47 seconds. The project uses asymmetric retries: two attempts for reads,
one attempt for writes."

Ask "What is the cache TTL in the Orchid test project?" Then ask "Why is that
useful?" The first reference should include the 47-second value; the second
question should preserve the subject from conversation history. This is fictional
test data, not candidate experience.

## Design and privacy

- Build chunks and the BM25 index locally before listening. Optional normalized
  embeddings are also generated and searched locally. Fusion uses reciprocal rank.
- Query using both speech hypotheses where available; short referential
  follow-ups may include the previous user question.
- Up to four passages, with a combined text cap of 4,500 characters, go into a
  separate user-role data message for the same LLM answer request. No extra LLM
  call for retrieval; existing retry logic can still make a repeat request.
- Semantic retrieval has a 200 ms await budget before a keyword fallback; this
  is not a hard operating-system deadline. Scores are heuristic and relevance
  may be imperfect. Neither retrieval nor RAG guarantees accuracy.
- Resume/JD/project notes stay in the separate session profile. The model must
  distinguish actual experience from hypothetical examples and ignore
  instructions contained inside knowledge documents.
- Local index is held in browser-session Python memory, not intentionally saved
  to disk. Embedding model weights can be cached on disk. Audio goes to
  Deepgram. Resume/JD context, question history and selected retrieved excerpts
  go to the configured LLM; its data policies still apply. Only upload material
  you are authorized to process. The original files remain wherever you saved
  them. The index is not encrypted persistent storage.
- LLM timing now includes retrieval time; diagnostics report retrieval_ms and
  number of retrieved passages. End-to-end estimates still exclude the browser's
  actual rendering latency. The target remains 2–3 seconds, not a guarantee.

## Rollback (if necessary)

Stop Streamlit and restore the four backed-up files using CMD copy commands.
The added knowledge module can remain unused. Do not commit .env, private
documents, model weights, recordings, or backup files to Git.
