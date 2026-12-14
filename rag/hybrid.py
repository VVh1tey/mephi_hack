from hashlib import sha256

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from fastembed.rerank.cross_encoder import TextCrossEncoder
from huggingface_hub import snapshot_download

from retrieve import Neo4jQuery, RAG_DIR, lexical_search, prepare_index


E5_MODEL = "intfloat/e5-small-v2"
BGE_MODEL = "BAAI/bge-reranker-v2-m3-int8"
BGE_REPOSITORY = "onnx-community/bge-reranker-v2-m3-ONNX"
MODEL_CACHE = str(RAG_DIR / ".output" / "models")
VECTOR_INDEX = "mephi_rag_e5"
VECTOR_QUERY = """
CYPHER 25
MATCH (article:KbArticle)
SEARCH article IN (VECTOR INDEX mephi_rag_e5 FOR $embedding LIMIT 10) SCORE AS score
MATCH (article)-[:HAS_INTENT]->(intent:KbIntent)
MATCH (article)-[:DERIVED_FROM]->(source:KbDialogue)
OPTIONAL MATCH (article)-[:APPLIES_TO]->(device:KbDevice)
RETURN article.id AS article_id, article.name AS title, article.sub_intent AS sub_intent,
       article.search_text AS search_text, intent.name AS intent,
       collect(DISTINCT device.name) AS devices, score,
       source.id AS conversation_id, source.file AS source_file
ORDER BY score DESC, article_id
"""


def load_e5_encoder():
    if not any(model["model"] == E5_MODEL for model in TextEmbedding.list_supported_models()):
        TextEmbedding.add_custom_model(
            model=E5_MODEL, pooling=PoolingType.MEAN, normalization=True,
            sources=ModelSource(hf=E5_MODEL), dim=384, model_file="model.onnx",
        )
    return TextEmbedding(E5_MODEL, cache_dir=MODEL_CACHE, threads=2)


class HybridSearch:
    def __init__(self):
        self.encoder = load_e5_encoder()
        self.reranker = TextCrossEncoder(BGE_MODEL, cache_dir=MODEL_CACHE, threads=2)

    def prepare(self, query):
        prepare_index(query)
        query("""
            CREATE VECTOR INDEX mephi_rag_e5 IF NOT EXISTS
            FOR (article:KbArticle) ON article.e5_embedding
            OPTIONS {indexConfig: {`vector.dimensions`: 384, `vector.similarity_function`: 'cosine'}}
        """)
        articles = query("""
            MATCH (article:KbArticle)
            RETURN article.id AS id, article.name AS title, article.search_text AS text,
                   article.e5_signature AS signature
            ORDER BY id
        """)
        changed = []
        for article in articles:
            passage = f"passage: {article['title']}. {article['text'] or ''}"
            signature = sha256(f"{E5_MODEL}\n{passage}".encode()).hexdigest()
            if article["signature"] != signature:
                changed.append({"id": article["id"], "passage": passage, "signature": signature})
        for start in range(0, len(changed), 32):
            batch = changed[start:start + 32]
            embeddings = self.encoder.embed([row["passage"] for row in batch], batch_size=32)
            rows = [
                {"id": row["id"], "signature": row["signature"], "embedding": embedding.tolist()}
                for row, embedding in zip(batch, embeddings, strict=True)
            ]
            query("""
                UNWIND $rows AS row
                MATCH (article:KbArticle {id: row.id})
                SET article.e5_embedding = row.embedding, article.e5_signature = row.signature
            """, rows=rows)
        query("CALL db.awaitIndex($index, 20)", index=VECTOR_INDEX)
        return len(articles), len(changed)

    def search(self, query, message, *, intent=None, device=""):
        lexical = lexical_search(query, message, intent=intent, device=device)
        if lexical["status"] == "needs_context":
            return {**lexical, "stages": {}}
        text = f"{message} {device}".strip()
        embedding = next(iter(self.encoder.embed([f"query: {text}"]))).tolist()
        dense = query(VECTOR_QUERY, embedding=embedding)
        fused = {}
        for key, entries in (("lexical", lexical["articles"]), ("dense", dense)):
            for rank, entry in enumerate(entries, start=1):
                article = fused.setdefault(
                    entry["article_id"], {**entry, "rrf": 0.0, "lexical_score": None, "dense_score": None}
                )
                article[f"{key}_score"] = entry["score"]
                article["rrf"] += 1 / (60 + rank)
        shortlist = sorted(fused.values(), key=lambda row: (-row["rrf"], row["article_id"]))[:10]
        if shortlist:
            passages = [f"{row['title']}. {row['search_text'] or ''}" for row in shortlist]
            scores = self.reranker.rerank(text, passages)
            for row, score in zip(shortlist, scores, strict=True):
                row["rerank_score"] = float(score)
        ranked = sorted(shortlist, key=lambda row: (-row["rerank_score"], -row["rrf"]))
        return {
            "intent": intent,
            "status": "review_article" if ranked else "no_article",
            "articles": ranked,
            "draft": None,
            "stages": {
                "lexical": lexical["articles"], "dense": dense,
                "rrf": shortlist, "reranked": ranked,
            },
        }


if __name__ == "__main__":
    for repo, weights in ((E5_MODEL, "model.onnx"), (BGE_REPOSITORY, "onnx/model_int8.onnx")):
        snapshot_download(
            repo, cache_dir=MODEL_CACHE,
            allow_patterns=[weights, "*.json", "vocab.txt", "sentencepiece.bpe.model"],
        )
    total, changed = HybridSearch().prepare(Neo4jQuery())
    print(f"E5 vectors in Neo4j: {total} articles, {changed} updated.")
