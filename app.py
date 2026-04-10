import os
import re
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from huggingface_hub import login
from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi

# -----------------------------
# ENV
# -----------------------------
load_dotenv()
login(token=os.getenv("HF_TOKEN"))

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

PDF_PATH = "data/sample.pdf"
DB_PATH = "faiss_index"

print("File exists:", os.path.exists(PDF_PATH))

# -----------------------------
# MODELS
# -----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY")
)

# -----------------------------
# SPLITTER (OPTIMIZED)
# -----------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " "]
)

# -----------------------------
# LOAD / BUILD VECTOR STORE
# -----------------------------
if os.path.exists(DB_PATH):
    print("Loading existing vector store...")
    db = FAISS.load_local(
        DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()

else:
    print("Creating vector store...")

    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages")

    chunks = splitter.split_documents(documents)

    # -----------------------------
    # GENERIC METADATA (SOURCE AGNOSTIC)
    # -----------------------------
    for i, chunk in enumerate(chunks):
        chunk.metadata["source"] = PDF_PATH
        chunk.metadata["type"] = "document"
        chunk.metadata["chunk_id"] = i

    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(DB_PATH)

print("✅ Ready to query!")

# -----------------------------
# TOKENIZER (IMPROVED BM25)
# -----------------------------
def tokenize(text):
    return re.findall(r"\w+", text.lower())

# Build BM25 corpus
if "chunks" in locals():
    texts = [c.page_content for c in chunks]
else:
    texts = [doc.page_content for doc in splitter.split_documents(documents)]

tokenized_corpus = [tokenize(t) for t in texts]
bm25 = BM25Okapi(tokenized_corpus)

# -----------------------------
# RETRIEVAL (HYBRID)
# -----------------------------
def get_relevant_docs(query):

    # FAISS retrieval
    faiss_docs = db.similarity_search(query, k=10)

    # BM25 retrieval
    tokenized_query = tokenize(query)

    bm25_scores = bm25.get_scores(tokenized_query)

    top_bm25_idx = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:10]

    bm25_docs = [
        splitter.split_documents(documents)[i]
        for i in top_bm25_idx
    ]

    # Merge
    all_docs = faiss_docs + bm25_docs

    # Remove duplicates + noise filter
    unique_docs = list({d.page_content: d for d in all_docs}.values())
    unique_docs = [d for d in unique_docs if len(d.page_content) > 50]

    # Reranking
    pairs = [(query, d.page_content) for d in unique_docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, unique_docs), key=lambda x: x[0], reverse=True)

    return [doc for _, doc in ranked[:5]]

# -----------------------------
# CHAT LOOP
# -----------------------------
while True:
    query = input("\nAsk something about your PDF (or type 'exit'): ")

    if query.lower() == "exit":
        break

    docs = get_relevant_docs(query)

    context = "\n\n".join(d.page_content for d in docs)

    prompt = f"""
You are a strict document QA assistant.

RULES:
- Use ONLY the context below
- If answer is missing, say: "I don't know based on the document"
- Do NOT guess
- Be concise

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""

    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content)

    