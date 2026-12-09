"""
Retail RAG Engine: grounded product and policy retrieval.

Two interchangeable retrieval backends:
  * DENSE  - SentenceTransformers (all-MiniLM-L6-v2, 384-dim) + FAISS cosine index.
             Used when `sentence-transformers` and `faiss` are installed (notebooks,
             local development, full-size servers).
  * SPARSE - scikit-learn TF-IDF (word + character n-grams) + cosine similarity.
             Used automatically when the dense stack is unavailable, e.g. on Vercel
             serverless functions where PyTorch exceeds the 250 MB bundle limit.

Both backends expose the same `search_products` / `search_policy` interface and
return the same grounded citations (product_id / policy_id).
"""
import numpy as np


class RetailRAGEngine:
    def __init__(self, catalog_df, policies_dict, embed_model_name='all-MiniLM-L6-v2',
                 prefer_dense=True):
        self.catalog = catalog_df.drop_duplicates(subset=['product_id']).reset_index(drop=True).copy()
        self.policies = policies_dict or {}
        self.pol_keys = list(self.policies.keys())
        self.backend = None
        if prefer_dense:
            self._init_dense(embed_model_name)
        if self.backend is None:
            self._init_sparse()

    # ------------------------------------------------------------------
    # Backend initialisation
    # ------------------------------------------------------------------
    def _product_docs(self):
        cols = [c for c in ['product_title', 'category', 'sub_category', 'brand', 'color',
                            'material', 'recommended_use_case', 'style_tags', 'product_description']
                if c in self.catalog.columns]
        return self.catalog[cols].fillna('').astype(str).agg(' '.join, axis=1).tolist()

    def _policy_docs(self):
        return [f'{k}: {v}' for k, v in self.policies.items()]

    def _init_dense(self, model_name):
        try:
            from sentence_transformers import SentenceTransformer
            import faiss
        except ImportError:
            return
        try:
            self.model = SentenceTransformer(model_name)
            p_embs = self.model.encode(self._product_docs(), convert_to_numpy=True)
            faiss.normalize_L2(p_embs)
            self.p_index = faiss.IndexFlatIP(p_embs.shape[1])
            self.p_index.add(p_embs)
            if self.pol_keys:
                pol_embs = self.model.encode(self._policy_docs(), convert_to_numpy=True)
                faiss.normalize_L2(pol_embs)
                self.pol_index = faiss.IndexFlatIP(pol_embs.shape[1])
                self.pol_index.add(pol_embs)
            self.backend = 'dense-minilm-faiss'
        except Exception:
            self.backend = None

    def _init_sparse(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_union
        self.vec = make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english'),
            TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True),
        )
        self.p_matrix = self.vec.fit_transform(self._product_docs())
        if self.pol_keys:
            self.pol_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english')
            self.pol_matrix = self.pol_vec.fit_transform(self._policy_docs())
        self.backend = 'sparse-tfidf'

    # ------------------------------------------------------------------
    # Scoring helpers (return (scores, indices) sorted best-first)
    # ------------------------------------------------------------------
    def _rank_products(self, query, n):
        if self.backend == 'dense-minilm-faiss':
            import faiss
            q = self.model.encode([query], convert_to_numpy=True)
            faiss.normalize_L2(q)
            scores, idx = self.p_index.search(q, n)
            return scores[0], idx[0]
        sims = (self.p_matrix @ self.vec.transform([query]).T).toarray().ravel()
        idx = np.argsort(-sims)[:n]
        return sims[idx], idx

    def _rank_policies(self, query):
        if self.backend == 'dense-minilm-faiss':
            import faiss
            q = self.model.encode([query], convert_to_numpy=True)
            faiss.normalize_L2(q)
            scores, idx = self.pol_index.search(q, 1)
            return float(scores[0][0]), int(idx[0][0])
        sims = (self.pol_matrix @ self.pol_vec.transform([query]).T).toarray().ravel()
        best = int(np.argmax(sims))
        return float(sims[best]), best

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------
    def search_products(self, query, top_k=3, max_price=None, category=None):
        n = min(len(self.catalog), max(top_k * 8, 24))
        scores, indices = self._rank_products(query, n)
        results = []
        for score, idx in zip(scores, indices):
            if idx < 0:
                continue
            item = self.catalog.iloc[int(idx)]
            if max_price is not None and float(item['final_price']) > float(max_price):
                continue
            if category and category.lower() not in str(item['category']).lower():
                continue
            rec = item.to_dict()
            rec['_score'] = round(float(score), 4)
            results.append(rec)
            if len(results) >= top_k:
                break
        return results

    def search_policy(self, query):
        if not self.pol_keys:
            return None, None
        _, best = self._rank_policies(query)
        pol_id = self.pol_keys[best]
        return pol_id, self.policies[pol_id]
