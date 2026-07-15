from src.loader import MainLoader
from src.chunker import Chunker
from src.vectorizer import Vectorizer

a = MainLoader()
doc = a.allfileloader()

ch = Chunker(doc)
chunk = ch.recursive_chunking()
b = ch.semantic_chunking()
c = ch.paragraph_chunking()
d = ch.fixed_chunks()

vc = Vectorizer(chunk)
# vc.dense_vectorizer()
vc.sparse_vectorizer()
vc.create_graph_db()

