# KnowledgeBase-RAG-LLM-System

A local knowledge base upload and RAG-powered question answering project built with Streamlit.

Suitable as an introductory hands-on project for learning local knowledge base QA systems and Retrieval-Augmented Generation (RAG).

## Features

* Upload `.txt` files through the web interface, automatically split the documents, and store them in a Chroma vector database.
* Ask questions in a chat-style interface, with answers enhanced by retrieval from the knowledge base (RAG).
* View the conversation history, stream answers, and see which files each answer was retrieved from.
* Tech Stack: Python / Streamlit / LangChain / Chroma / Embeddings / Qwen ChatModel

---

## System Overview

### 1) Knowledge Base Management (Upload)

- Upload text files through the Streamlit web interface
- Automatically read and process document content
- Split documents using `RecursiveCharacterTextSplitter`
- Store document embeddings in a persistent local Chroma vector database
- Prevent duplicate uploads using **MD5 hash-based deduplication**

### 2) RAG-Powered Chat Assistant

- Interactive chat interface built with Streamlit
- Display conversation history using `session_state`
- LangChain pipeline: `Retrieval -> Prompt -> LLM -> Output`
- Support real-time streaming responses
- Persist chat history using `FileChatMessageHistory`

---

## Tests

The tests use a fake model and need no API key:

```bash
pip install -r requirements.txt pytest
python -m pytest tests
```

## My Changes

- Store each chunk's file name and upload time, which were silently dropped before
- Retrieve the top 3 chunks instead of 1
- Keep a separate chat history for each browser session
- Tell the model to say it does not know when the documents have no answer
- Show the source files under each answer
- Fix an import and a `pyarrow` version that broke the chat page on a fresh install

## Acknowledgements

This project is based on the RAG customer service project from a public LLM course by Heima (黑马程序员), including its sample documents in `assets/`. My changes are listed above.
