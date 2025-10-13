import os
import fitz  # PyMuPDF
import numpy as np
import faiss
from fastapi import FastAPI, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import pickle
import pandas as pd
import uuid
import threading
import datetime
from fastapi.middleware.cors import CORSMiddleware


# -----------------------
# CONFIG
# -----------------------
load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in .env")
genai.configure(api_key=GEMINI_KEY)

DOCS_PATH = "docs"
DB_PATH = "document_db"
os.makedirs(DB_PATH, exist_ok=True)

DOCS_CACHE_FILE = os.path.join(DB_PATH, "documents.pkl")
EMBED_CACHE_FILE = os.path.join(DB_PATH, "embeddings.npy")
FAISS_INDEX_FILE = os.path.join(DB_PATH, "faiss.index")
PROCESSED_FILES_FILE = os.path.join(DB_PATH, "processed_files.pkl")
CHAT_HISTORY_FILE = os.path.join(DB_PATH, "chat_history.xlsx")

# -----------------------
# APP INIT
# -----------------------
app = FastAPI(title="Document Q&A Chatbot")

# Enable CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/ui", StaticFiles(directory="ui"), name="ui")

@app.get("/")
def serve_ui():
    return FileResponse("ui/index.html")

# -----------------------
# LOAD LOCAL EMBEDDING MODEL
# -----------------------
EMBED_MODEL = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------
# THREAD LOCKS
# -----------------------
faiss_lock = threading.Lock()
history_lock = threading.Lock()

# -----------------------
# HELPER FUNCTIONS
# -----------------------
def extract_text_from_pdf(file_path):
    text = ""
    with fitz.open(file_path) as pdf:
        for page in pdf:
            text += page.get_text()
    return text

def embed_text(texts):
    embeddings = EMBED_MODEL.encode(texts, convert_to_numpy=True)
    return np.array(embeddings, dtype='float32')

def load_documents_and_embeddings():
    """Load documents and embeddings from disk if available, else compute."""
    documents = []
    embeddings = np.zeros((0, EMBED_MODEL.get_sentence_embedding_dimension()), dtype='float32')
    faiss_index = None
    processed_files = set()

    # Load previously processed files
    if os.path.exists(PROCESSED_FILES_FILE):
        with open(PROCESSED_FILES_FILE, "rb") as f:
            processed_files = pickle.load(f)

    # Load existing documents & embeddings
    if os.path.exists(DOCS_CACHE_FILE) and os.path.exists(EMBED_CACHE_FILE) and os.path.exists(FAISS_INDEX_FILE):
        with open(DOCS_CACHE_FILE, "rb") as f:
            documents = pickle.load(f)
        embeddings = np.load(EMBED_CACHE_FILE)
        faiss_index = faiss.read_index(FAISS_INDEX_FILE)

    # Process new files only
    new_documents = []
    new_embeddings_list = []

    for fname in os.listdir(DOCS_PATH):
        if fname in processed_files:
            continue  # Skip already processed files

        fpath = os.path.join(DOCS_PATH, fname)
        if fname.lower().endswith(".pdf"):
            text = extract_text_from_pdf(fpath)
        elif fname.lower().endswith(".txt"):
            with open(fpath, "r", encoding="utf-8") as f:
                text = f.read()
        else:
            continue

        # Split into 500-character chunks
        chunk_size = 500
        for i in range(0, len(text), chunk_size):
            chunk = text[i:i+chunk_size]
            if chunk.strip():
                new_documents.append(chunk)
                new_embeddings_list.append(chunk)

        processed_files.add(fname)

    if new_documents:
        new_embeddings = embed_text(new_embeddings_list)
        with faiss_lock:  # ensure safe update of FAISS index
            if embeddings.size == 0:
                embeddings = new_embeddings
                faiss_index = faiss.IndexFlatL2(new_embeddings.shape[1])
            else:
                embeddings = np.vstack([embeddings, new_embeddings])
            faiss_index.add(new_embeddings)

        documents.extend(new_documents)

        # Save updated data
        with open(DOCS_CACHE_FILE, "wb") as f:
            pickle.dump(documents, f)
        np.save(EMBED_CACHE_FILE, embeddings)
        faiss.write_index(faiss_index, FAISS_INDEX_FILE)
        with open(PROCESSED_FILES_FILE, "wb") as f:
            pickle.dump(processed_files, f)

        print(f"Processed {len(new_documents)} new document chunks.")

    return documents, embeddings, faiss_index

# -----------------------
# LOAD DOCUMENTS & EMBEDDINGS
# -----------------------
DOCUMENTS, EMBEDDINGS, FAISS_INDEX = load_documents_and_embeddings()
EMB_DIM = EMBEDDINGS.shape[1]

# -----------------------
# ROUTE: Ask a question with session support
# -----------------------
@app.post("/ask")
async def ask_question(question: str = Form(...), session_id: str = Form(None)):
    try:
        if not question.strip():
            return JSONResponse({"error": "Question is empty!"}, status_code=400)

        # Generate session_id if missing
        if session_id is None:
            session_id = str(uuid.uuid4())

        # -------------------------------
        # Load previous session Q&A for context
        # -------------------------------
        with history_lock:
            if os.path.exists(CHAT_HISTORY_FILE):
                df_all = pd.read_excel(CHAT_HISTORY_FILE)
                # Filter last 3 Q&A of this session for context
                previous_qas = df_all[df_all["session_id"] == session_id].tail(3).to_dict('records')
            else:
                df_all = pd.DataFrame(columns=["session_id", "question", "answer", "datetime"])
                previous_qas = []

        # Build previous conversation context
        context_text_for_ai = ""
        for qa in previous_qas:
            context_text_for_ai += f"Q: {qa['question']}\nA: {qa['answer']}\n"

        # -------------------------------
        # Embed question and search FAISS
        # -------------------------------
        q_emb = embed_text([question]).reshape(1, -1)
        with faiss_lock:
            D, I = FAISS_INDEX.search(q_emb, k=3)
        context_chunks = [DOCUMENTS[i] for i in I[0]]
        context_text = "\n".join(context_chunks)

        # -------------------------------
        # Build prompt for AI
        # -------------------------------
        prompt = f"""
        You are a helpful AI assistant. Use ONLY the information from the document chunks below
        and the previous conversation to answer the user's question.

        If user asks for email for queries or contact show this email:
        ask-us@panha.in

        If user asks about phone number show this number with hyperlinked text:
        9152097846 | 02261538137


        Previous conversation:
        {context_text_for_ai}

        Document chunks:
        {context_text}

        Current question:
        {question}

        Answer:
        """
        model_name = os.getenv("MODEL_NAME", "gemini-2.5-flash")
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(prompt)
        answer = response.text.strip()

        # -------------------------------
        # Append current Q&A to single Excel file
        # -------------------------------

        now = datetime.datetime.now() 
        new_row = {
            "session_id": session_id,
            "question": question,
            "answer": answer,
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S")
        }

        with history_lock:
            df_all = pd.concat([df_all, pd.DataFrame([new_row])], ignore_index=True)
            df_all.to_excel(CHAT_HISTORY_FILE, index=False)

        return JSONResponse({"session_id": session_id, "answer": answer})

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
