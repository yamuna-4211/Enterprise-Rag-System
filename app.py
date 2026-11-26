import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from transformers import pipeline

st.set_page_config(page_title="Enterprise RAG System", layout="wide")
st.title("📄 Enterprise RAG System (Production Version)")

# -----------------------------
# CACHE MODELS (VERY IMPORTANT)
# -----------------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

@st.cache_resource
def load_llm():
    pipe = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_new_tokens=256,
        device=-1  # CPU
    )
    return HuggingFacePipeline(pipeline=pipe)

embeddings = load_embeddings()
llm = load_llm()

# -----------------------------
# Multiple PDF Upload
# -----------------------------
uploaded_files = st.file_uploader(
    "Upload one or more PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

# -----------------------------
# Persistent Vector DB
# -----------------------------
DB_PATH = "faiss_index"

def create_vectorstore(files):
    all_docs = []

    for file in files:
        with open(file.name, "wb") as f:
            f.write(file.read())

        loader = PyPDFLoader(file.name)
        docs = loader.load()
        all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    split_docs = splitter.split_documents(all_docs)

    vectorstore = FAISS.from_documents(split_docs, embeddings)
    vectorstore.save_local(DB_PATH)

    return vectorstore


if uploaded_files:

    if not os.path.exists(DB_PATH):
        with st.spinner("🔄 Creating vector database..."):
            vectorstore = create_vectorstore(uploaded_files)
        st.success("✅ Vector DB Created & Saved!")
    else:
        vectorstore = FAISS.load_local(
            DB_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
        st.success("✅ Loaded Existing Vector DB")

    retriever = vectorstore.as_retriever()

    # -----------------------------
    # CHAT MEMORY
    # -----------------------------
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    query = st.chat_input("Ask a question from the documents...")

    if query:

        # Add user message
        st.session_state.messages.append(
            {"role": "user", "content": query}
        )

        with st.chat_message("user"):
            st.markdown(query)

        with st.spinner("🧠 Thinking..."):
            retrieved_docs = retriever.invoke(query)

            context = "\n\n".join(
                [doc.page_content for doc in retrieved_docs]
            )

            prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}

Answer:
"""

            response = llm.invoke(prompt)

        # Add assistant message
        st.session_state.messages.append(
            {"role": "assistant", "content": response}
        )

        with st.chat_message("assistant"):
            st.markdown(response)

        # -----------------------------
        # Show Retrieved Chunks
        # -----------------------------
        with st.expander("📂 Retrieved Chunks"):
            for i, doc in enumerate(retrieved_docs):
                st.write(f"Chunk {i+1}")
                st.write(doc.page_content[:500])
                st.divider()