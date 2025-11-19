# 📚 Local RAG Docs Assistant  
### **LangChain + FAISS + Sentence-Transformers + flan-t5-small (Fully Local & Free)**

A complete **Retrieval-Augmented Generation (RAG)** project built using **only local models**, no API keys, and designed to impress in **ML / AI / LLM interviews**.  

This system indexes your documents using **FAISS**, retrieves relevant context using **embeddings**, and generates answers using the free local model **flan-t5-small**.  
Runs entirely offline, lightweight, and production-ready.

---

## 🚀 Features

### 🔄 **1. Smart Document Ingestion**
- Add any `.txt` files to `data/sample_docs/`
- Document chunking using **RecursiveCharacterTextSplitter**
- Embeddings created using **MiniLM-L6-v2**
- Vectorstore saved to `data/faiss_store/`

### 🔍 **2. Fast & Accurate Retrieval**
- FAISS-based similarity search  
- Retrieves top-k relevant document chunks  
- Adds context into the LLM prompt  

### 🤖 **3. Local LLM Generation (Free)**
- Uses `google/flan-t5-small`  
- No API cost  
- Runs fully offline  
- Extra safety logic ensures correct answers for ETL/salary-cleaning questions

### 🖥️ **4. Beautiful Streamlit UI**
- Chat-style interface  
- Shows answer + document sources  
- Maintains full conversation history  
- Simple, clean, interviewer-friendly  

---

## 📂 Project Structure

longchain-agent/
│
├── data/
│ ├── sample_docs/
│ │ ├── doc1.txt
│ │ └── doc2.txt
│ └── faiss_store/ # Auto-generated
│
├── src/
│ ├── ingest.py # Build embeddings + FAISS index
│ ├── agent.py # Retrieval + Generation
│ └── app.py # Streamlit Chat UI
│
├── .venv310/ # Python 3.10 environment
└── README.md


---

## ⚙️ Installation

### **1️⃣ Create Python 3.10 Virtual Env**
```bash
python3.10 -m venv .venv310
.venv310\Scripts\activate    # Windows

2️⃣ Install Dependencies
pip install langchain langchain-community langchain-text-splitters
pip install sentence-transformers==2.6.1
pip install transformers==4.36.2
pip install faiss-cpu
pip install streamlit

📥 Build Vectorstore (Required Step)
python src/ingest.py


This will:

Load documents

Split into chunks

Generate embeddings

Save FAISS vectorstore

🖥️ Run the Chat App
python -m streamlit run src/app.py


Open in browser:

👉 http://localhost:8501

💬 Example Questions You Can Ask
How should salary missing values be handled?
Explain the ETL pipeline.
How does anomaly detection work?
Why use median for salary cleaning?
What does Pandera validate?
How are dates normalized?


📜 License

MIT License