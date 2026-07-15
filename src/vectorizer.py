from langchain_chroma import Chroma
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import TFIDFRetriever
import pickle
import os
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(
    model_name = EMBEDDING_MODEL
)

class Vectorizer:
    def __init__(self, chunks = None):
        self.chunks = chunks

    def dense_vectorizer(self):
        CHROM_DIR = "dense_db"
        if Path(CHROM_DIR).exists():
            print("Using Existing Dense DB...")
            db = Chroma(
                persist_directory=CHROM_DIR,
                embedding_function=embeddings
            )
        else:
            print("Creating a Dense DB...")
            db = Chroma.from_documents(
                self.chunks,
                embeddings,
                persist_directory=CHROM_DIR
            )

        print("Dense DB Loaded sucessfully and documents loaded into Dense DB.")
        return db
    
    def sparse_vectorizer(self):
        retriever = TFIDFRetriever.from_documents(self.chunks)

        with open("tfidf_retrievel.pkl", "wb") as f:
            pickle.dump(retriever, f)
            print("Sparse Vector DB created Sucessfully!")

    def create_graph_db(self, threshold = 0.5):
        GRAPH_PATH = "graph.pkl"
        VECTOR_DB_PATH = "dense_db"

        os.makedirs("dense_db", exist_ok=True)

        if Path(GRAPH_PATH).exists():
            
            db = Chroma(
                persist_directory=VECTOR_DB_PATH,
                embedding_function=embeddings
            )

            with open(GRAPH_PATH, "rb") as f:
                graph = pickle.load(f)

            print("Graph Vector store loaded.")
            return db, graph
        
        db = Chroma.from_documents(
            self.chunks,
            embeddings,
            persist_directory=VECTOR_DB_PATH
        )

        graph = nx.Graph()

        texts = [chunk.page_content for chunk in self.chunks]
        vectors = embeddings.embed_documents(texts)

        for i, chunk in enumerate(self.chunks):
            graph.add_node(
                i, 
                text = chunk.page_content,
                metadata = chunk.metadata
            )

        for i in range(len(self.chunks)):
            for j in range(i + 1, len(self.chunks)):

                score = cosine_similarity(
                    [vectors[i]],
                    [vectors[j]]
                )[0][0]

            if score > threshold:
                graph.add_edge(
                    i, 
                    j,
                    weight = float(score)
                )

        with open(GRAPH_PATH, "wb") as f:
            pickle.dump(graph, f)

        print("Graph Vector store is created.")

        return db, graph