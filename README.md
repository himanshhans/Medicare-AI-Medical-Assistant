# Medical Chatbot

A retrieval augmented generation (RAG) chatbot that answers medical questions using the document chunks stored in its local FAISS vector store. It presents a Streamlit chat interface and shows the source passages used for each answer.

## How it works

1. The question is matched against the local FAISS index in `vectorstore/db_faiss`.
2. The three most relevant document chunks are passed as context to the configured Groq model.
3. The app displays the answer and the retrieved sources, including page numbers when available.

The current embedding model is `sentence-transformers/all-MiniLM-L6-v2`. The language model configured in `connect_with_llm.py` is `qwen/qwen3.8-27b` on Groq.

## Requirements

- Python 3.10 or newer
- A Groq API key
- Internet access on first run to download the embedding model, and when making requests to Groq

## Setup

From the `Medical_Chatbot` directory, create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux: source .venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file in this directory and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Do not commit the `.env` file or share the key.

## Run the chatbot

Make sure the working directory is `Medical_Chatbot`, then run:

```bash
streamlit run chatbot.py
```

Streamlit prints a local URL in the terminal. Open it in a browser, enter a medical question, and expand **Sources** under an answer to inspect the retrieved passages. Use **Clear chat** in the sidebar to reset the conversation.

The `vectorstore/db_faiss` index is expected to exist before launch. The source PDF is in `data/`; changing that PDF does not automatically rebuild the index.

## Command-line query

The RAG chain can also be called without the Streamlit interface:

```bash
python connect_with_llm.py
```

Enter a question when prompted. The script prints the answer and metadata for the retrieved documents.

## Medical disclaimer

This chatbot provides information from its indexed medical reference material. It can be incomplete or incorrect and is not a substitute for diagnosis, treatment, or advice from a qualified healthcare professional. For urgent or emergency symptoms, contact local emergency services.
