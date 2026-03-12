import os
import faiss
import numpy as np
import pickle
from typing import List, Any
from sentence_transformers import SentenceTransformer
from app.utils.embedding import EmbeddingPipeline
from pprint import pprint
from pathlib import Path
from logging import Logger

root = Path.cwd()


class FaissVectorStore:
    def __init__(
        self,
        logger: Logger,
        persist_dir: str = root,
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index = None
        self.metadata = []
        self.embedding_model = embedding_model
        self.model = SentenceTransformer(embedding_model)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.logger = logger
        logger.info("Loaded embedding model: {embedding_model}")

    def build_from_blocks(self, documents: List[Any]):
        self.logger.info(
            f"Building vector store from {len(documents)} raw documents..."
        )
        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        embeddings = emb_pipe.embed_chunks(documents)
        metadatas = [{"text": block["data"]} for block in blocks["blocks"]]
        self.add_embeddings(np.array(embeddings).astype("float32"), metadatas)
        self.save()
        self.logger.info(f"Vector store built and saved to {self.persist_dir}")

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Any] = None):
        dim = embeddings.shape[1]
        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)
        if metadatas:
            self.metadata.extend(metadatas)
        self.logger.info(f"Added {embeddings.shape[0]} vectors to Faiss index.")

    def save(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        faiss.write_index(self.index, faiss_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
        self.logger.info(f"Saved Faiss index and metadata to {self.persist_dir}")

    def load(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        self.index = faiss.read_index(faiss_path)
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)
        self.logger.info(f"Loaded Faiss index and metadata from {self.persist_dir}")

    def search(self, query_embedding: np.ndarray, top_k: int = 5):
        D, I = self.index.search(query_embedding, top_k)
        results = []
        for idx, dist in zip(I[0], D[0]):
            meta = self.metadata[idx] if idx < len(self.metadata) else None
            results.append({"index": idx, "distance": dist, "metadata": meta})
        return results

    def query(self, query_text: str, top_k: int = 5):
        self.logger.info(f"Querying vector store for: '{query_text}'")
        query_emb = self.model.encode([query_text]).astype("float32")
        return self.search(query_emb, top_k=top_k)


# Example usage
if __name__ == "__main__":
    import json
    from pathlib import Path

    with open(f"{root}/docling_block_output.json", "r") as f:
        blocks = json.load(f)

    store = FaissVectorStore("faiss_store")
    store.build_from_blocks(blocks)
    store.load()
    result = store.query("Do they look for full stack developer?", top_k=3)
    pprint(result[0])
