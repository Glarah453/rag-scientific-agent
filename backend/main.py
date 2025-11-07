"""
pip install "langchain==0.1.20" "langchain-core==0.1.53" "langchain-community==0.0.38" "faiss-cpu" "sentence-transformers" "pypdf" "fastapi" "uvicorn[standard]"
"""

from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from typing import List
import os
import traceback

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_openai import OpenAI

load_dotenv()
app = FastAPI()

# CORS (para conectar con Next.js)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
INDEX_DIR = os.path.join(UPLOAD_DIR, "faiss_index")

os.makedirs(UPLOAD_DIR, exist_ok=True)

class Question(BaseModel):
    query: str


# -------------------------- SUBIR Y PROCESAR PDF --------------------------
@app.post("/upload")
async def upload_pdfs(files: List[UploadFile]):
    try:
        all_docs = []
        for file in files:
            file_path = os.path.join(UPLOAD_DIR, file.filename)
            with open(file_path, "wb") as f:
                f.write(await file.read())

            loader = PyPDFLoader(file_path)
            docs = loader.load()
            all_docs.extend(docs)

        if not all_docs:
            raise HTTPException(status_code=400, detail="No se pudieron cargar los documentos PDF.")

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(all_docs)

        embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

        if os.path.exists(INDEX_DIR):
            vectordb = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
            vectordb.add_documents(chunks)
        else:
            vectordb = FAISS.from_documents(chunks, embeddings)

        vectordb.save_local(INDEX_DIR)

        return {"message": f"{len(files)} PDF(s) procesados e indexados correctamente", "chunks": len(chunks)}

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error procesando PDFs: {str(e)}")



# -------------------------- PREGUNTAR AL MODELO --------------------------
@app.post("/ask")
async def ask_question(question: Question):
    try:
        if not os.path.exists(INDEX_DIR):
            raise HTTPException(status_code=404, detail="No hay índice FAISS cargado. Sube al menos un PDF primero.")

        embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)

        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        llm = OpenAI(
            model="openai/gpt-oss-20b",
            base_url="http://127.0.0.1:1235/v1",
            api_key="lm-studio",
        )

        prompt = ChatPromptTemplate.from_template("""
        Usa el siguiente contexto para responder la pregunta científica del usuario de manera completa y formal.
        CONTEXTO:
        {context}
        ---
        PREGUNTA:
        {input}
        """)

        document_chain = create_stuff_documents_chain(llm, prompt)
        retrieval_chain = create_retrieval_chain(retriever, document_chain)

        result = retrieval_chain.invoke({"input": question.query})
        return {"answer": result["answer"]}

    except HTTPException as e:
        raise e
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error al generar respuesta: {str(e)}")



