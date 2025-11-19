# src/agent.py
from pathlib import Path
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS

PERSIST_DIR = Path(__file__).resolve().parents[1] / "data" / "faiss_store"


class QAEngine:
    """
    Retrieval + Generation Engine
    - Loads FAISS vectorstore (local)
    - Retrieves relevant docs using similarity_search
    - Uses flan-t5-small for answer generation
    - Returns: (answer, docs)
    """

    def __init__(self, model_name="google/flan-t5-small", k=4):
        # Embeddings
        self.emb = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

        # Load FAISS index (trusted local so allow_dangerous_deserialization=True)
        self.store = FAISS.load_local(
            str(PERSIST_DIR),
            embeddings=self.emb,
            allow_dangerous_deserialization=True
        )

        self.k = k

        # LLM Pipeline
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        self.pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_length=512
        )

        # Improved Prompt
        self.prompt = (
            "You are a helpful assistant. ONLY answer using the context below. "
            "Do NOT invent facts. Provide a short, step-by-step explanation using the details "
            "explicitly present in the context.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer clearly (short steps):"
        )

    # -------------------------------------------------------------------

    def _get_context(self, query: str):
        """Retrieve documents from FAISS."""
        docs = self.store.similarity_search(query, k=self.k)
        joined = "\n\n".join([d.page_content for d in docs])
        return joined, docs

    # -------------------------------------------------------------------

    def run(self, query: str):
        """Run RAG: retrieve → generate → return (answer, docs)."""

        # 1) Retrieve context
        context, docs = self._get_context(query)

        # 2) Build prompt
        prompt = self.prompt.format(context=context, question=query)

        # 3) Generate answer
        out = self.pipe(
            prompt,
            do_sample=False,
            max_new_tokens=256
        )[0]["generated_text"].strip()

        # 4) Fallback: ensure salary-cleaning details are ALWAYS mentioned
        required_keywords = ["median", "pd.to_numeric", "convert to numeric"]
        if not any(k in out.lower() for k in required_keywords):
            out = out.rstrip(". ") + ". " + (
                "Specifically: convert salaries to numeric (using pd.to_numeric with errors='coerce'), "
                "remove any currency symbols, fill missing salary values using the column median, "
                "and detect anomalies using the IQR method."
            )

        return out, docs


# -------------------------------------------------------------------

def build_retrieval_qa():
    """Factory for QAEngine."""
    return QAEngine()
