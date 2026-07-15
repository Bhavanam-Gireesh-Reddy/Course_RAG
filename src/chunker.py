from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

embeddings = HuggingFaceEmbeddings(
    model_name = EMBEDDING_MODEL
)

class Chunker:
    def __init__(self, documents):
        self.documents = documents

    def recursive_chunking(self):
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size = 1000,
            chunk_overlap = 100,
        )

        chunks = text_splitter.split_documents(self.documents)

        print("Recursive chunks created Sucessfully!")
        print(f"Chunks created: {len(chunks)}")

        return chunks
    
    def semantic_chunking(self):
        text_splitter = SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type="percentile"
        )

        chunks = text_splitter.split_documents(self.documents)

        print("Semantic chunks created Sucessfully!")
        print(f"Chunks created: {len(chunks)}")

        return chunks
    
    def paragraph_chunking(self):
        text_splitter = CharacterTextSplitter(
            separator="\n\n",
            chunk_size = 4000,
            chunk_overlap = 0,
        )

        chunks = text_splitter.split_documents(self.documents)

        print("Paragraph chunks created Sucessfully!")
        print(f"Chunks created: {len(chunks)}")

        return chunks
    
    def fixed_chunks(self):
        text_splitter = CharacterTextSplitter(
            chunk_size = 500
        )

        chunks = text_splitter.split_documents(self.documents)

        print("Fixed chunks created Sucessfully!")
        print(f"Chunks created: {len(chunks)}")

        return chunks