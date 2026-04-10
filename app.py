import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from huggingface_hub import login
# Load env variables
load_dotenv()


login(token=os.getenv("HF_TOKEN"))

# Silence unnecessary logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Paths
PDF_PATH = "data/sample.pdf"
DB_PATH = "faiss_index"

# Debug check
print("File exists:", os.path.exists(PDF_PATH))

# Load embedding model (fast + lightweight)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load or create FAISS DB
if os.path.exists(DB_PATH):
    print("Loading existing vector store...")
    db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)

else:
    print("Creating vector store for the first time...")

    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks")

    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(DB_PATH)

    print("Vector store saved!")

print("✅ Ready to query!")

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",  
    api_key=os.getenv("GROQ_API_KEY")
)

# Query loop
while True:
    query = input("\nAsk something about your PDF (or type 'exit'): ")

    if query.lower() == "exit":
        break

    # Retrieve relevant chunks
    docs = db.similarity_search(query, k=5)

    context = ""

    for i, doc in enumerate(docs):
        context += f"\n[Chunk {i+1} | Page {doc.metadata.get('page', 'N/A')}]\n"
        context += doc.page_content + "\n"

    # Generate answer
    prompt = f"""
You are a strict AI assistant.

Rules:
1. Answer ONLY using the provided context.
2. Do NOT add outside knowledge.
3. If answer is not found, say: "I don't know based on the document."
4. Keep answers clear and concise.

Context:
{context}

Question:
{query}

Answer:
"""
    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content)
    # print("\nSources:")
    # for i, doc in enumerate(docs):
    #     print(f"Chunk {i+1} | Page {doc.metadata.get('page', 'N/A')}")