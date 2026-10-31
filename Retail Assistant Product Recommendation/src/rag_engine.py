"""
SentenceTransformers and FAISS Vector Search Engine
"""
class RetailRAGEngine:
    def __init__(self, catalog_df, policies_dict, embed_model_name='all-MiniLM-L6-v2'):
        self.catalog = catalog_df.drop_duplicates(subset=['product_id']).copy()
        self.policies = policies_dict
        self._init_models(embed_model_name)
        
    def _init_models(self, model_name):
        try:
            from sentence_transformers import SentenceTransformer
            import faiss
            self.model = SentenceTransformer(model_name)
            p_docs = self.catalog['product_title'].tolist()
            p_embs = self.model.encode(p_docs, convert_to_numpy=True)
            faiss.normalize_L2(p_embs)
            self.p_index = faiss.IndexFlatIP(384)
            self.p_index.add(p_embs)
            
            self.pol_keys = list(self.policies.keys())
            pol_texts = [f'{k}: {v}' for k, v in self.policies.items()]
            pol_embs = self.model.encode(pol_texts, convert_to_numpy=True)
            faiss.normalize_L2(pol_embs)
            self.pol_index = faiss.IndexFlatIP(384)
            self.pol_index.add(pol_embs)
            self.has_faiss = True
        except ImportError:
            self.has_faiss = False

    def search_products(self, query, top_k=3, max_price=None, category=None):
        if not self.has_faiss:
            hits = self.catalog
            if max_price:
                hits = hits[hits['final_price'] <= max_price]
            if category:
                hits = hits[hits['category'].str.lower() == category.lower()]
            return hits.head(top_k).to_dict(orient='records')
            
        import faiss
        q_emb = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        scores, indices = self.p_index.search(q_emb, top_k * 4)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            item = self.catalog.iloc[idx]
            if max_price and item['final_price'] > max_price:
                continue
            if category and category.lower() not in item['category'].lower():
                continue
            results.append(item.to_dict())
            if len(results) >= top_k:
                break
        return results

    def search_policy(self, query):
        if not self.has_faiss:
            return list(self.policies.keys())[0], list(self.policies.values())[0]
            
        import faiss
        q_emb = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        scores, indices = self.pol_index.search(q_emb, 1)
        pol_id = self.pol_keys[indices[0][0]]
        return pol_id, self.policies[pol_id]
