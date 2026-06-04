# pip install pdfplumber langchain langchain-chroma langchain-openai pydantic

import os
import logging
from typing import List, Optional
import pdfplumber
from pydantic import BaseModel, Field
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# Configure terminal-style logging for cold, calculated execution monitoring.
logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger(__name__)

class ZoningMetrics(BaseModel):
    """Strict schema to force the AI into generating predictable, typed data."""
    zoning_code: str = Field(description="The exact alphanumeric municipal zoning code.")
    base_far: float = Field(description="The maximum Floor Area Ratio as a decimal. Return 0.0 if none.")
    base_density_per_acre: float = Field(description="The maximum allowed dwelling units per acre. Return 0.0 if none.")
    allows_ab_2345: bool = Field(description="True if the zone permits multi-family or state density bonuses, else False.")

class NLPEngine:
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        # For production speed, we initialize standard high-performance embeddings.
        # This can be swapped to local Ollama embeddings to cut API costs during testing.
        self.embeddings = OpenAIEmbeddings()
        self.vector_store = self._initialize_vector_store()

    def _initialize_vector_store(self) -> Chroma:
        """Initializes the persistent local database for semantic legal search."""
        logger.info(f"Initializing ChromaDB at {self.persist_directory}")
        return Chroma(
            collection_name="municipal_codes",
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory
        )

    def ingest_zoning_pdf(self, pdf_path: str) -> int:
        """Parses a dense municipal PDF and embeds it into the vector database."""
        if not os.path.exists(pdf_path):
            logger.error(f"File not found: {pdf_path}")
            return 0

        logger.info(f"Extracting raw text from: {pdf_path}")
        raw_text = ""
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    # We extract text while maintaining relative layout structure.
                    text = page.extract_text(layout=True)
                    if text:
                        raw_text += text + "\n"
        except Exception as e:
            logger.error(f"Failed to parse PDF: {e}")
            return 0

        logger.info("Slicing text into context-aware chunks.")
        # Legal texts require large chunks with heavy overlap to maintain clause context.
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=250,
            separators=["\n\n", "\n", ".", " "]
        )
        
        chunks = text_splitter.split_text(raw_text)
        documents = [Document(page_content=chunk, metadata={"source": pdf_path}) for chunk in chunks]

        logger.info(f"Embedding {len(documents)} chunks into local vector store.")
        self.vector_store.add_documents(documents)
        return len(documents)

    def extract_zoning_metrics(self, zoning_code: str) -> Optional[ZoningMetrics]:
        """Executes a semantic search and forces the LLM to return validated JSON."""
        logger.info(f"Executing semantic extraction for zoning code: {zoning_code}")
        
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 5})
        relevant_docs = retriever.invoke(f"What are the development standards, FAR, and density for {zoning_code}?")
        
        if not relevant_docs:
            logger.warning(f"No relevant legal text found for {zoning_code}.")
            return None

        context = "\n\n".join([doc.page_content for doc in relevant_docs])

        # We deploy a strict prompt template to eliminate hallucination vectors.
        system_prompt = """
        You are an elite commercial real estate attorney.
        Analyze the provided municipal zoning code context.
        Extract the exact base Floor Area Ratio (FAR) and base density per acre.
        Determine if the zone allows for multi-family residential, making it eligible for AB 2345.
        Do not guess; if the data is missing, output 0.0 or False.
        
        Context:
        {context}
        """
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "Extract the metrics for {zoning_code}.")
        ])

        # Initialize the LLM and bind the strict Pydantic schema to its output mechanism.
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
        structured_llm = llm.with_structured_output(ZoningMetrics)

        extraction_chain = prompt | structured_llm

        try:
            result = extraction_chain.invoke({"context": context, "zoning_code": zoning_code})
            logger.info(f"Extraction successful: {result.json()}")
            return result
        except Exception as e:
            logger.error(f"Extraction failed or validation error: {e}")
            return None
