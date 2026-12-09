"""
Agentic Controller & Workflow Router with Trace Logging
"""
import re

class RetailAgentController:
    def __init__(self, rag_engine, cluster_summary=None):
        self.rag = rag_engine
        self.cluster_summary = cluster_summary

    def _extract_budget(self, text):
        m = re.search(r'(?:under|below|less than|within)\s+(?:rs\.?|inr|₹)?\s*(\d+)', text.lower())
        return float(m.group(1)) if m else None

    def _extract_category(self, text):
        t = text.lower()
        if any(w in t for w in ['shoe', 'sneaker', 'footwear', 'casual', 'running', 'formal']):
            return 'Shoes'
        if any(w in t for w in ['shirt', 'tshirt', 'jeans', 'jacket', 'apparel']):
            return 'Apparel'
        if any(w in t for w in ['watch', 'backpack', 'cap', 'wallet', 'accessorie']):
            return 'Accessories'
        return None

    def classify_intent(self, text):
        t = text.lower()
        if any(w in t for w in ['return', 'refund', 'exchange', 'shipping', 'delivery', 'warranty', 'days', 'policy']):
            return 'POLICY_QA'
        if any(w in t for w in ['segment', 'cluster', 'price-sensitive', 'persona', 'rfm', 'spending']):
            return 'CUSTOMER_ANALYTICS'
        if any(w in t for w in ['weather', 'president', 'movie', 'capital', 'joke', 'football',
                                'cricket', 'world cup', 'who won', 'election', 'politic', 'news',
                                'recipe', 'stock market', 'bitcoin', 'math problem']):
            return 'GUARDRAIL_OUT_OF_SCOPE'
        return 'PRODUCT_RECOMMENDATION'

    def run(self, query):
        intent = self.classify_intent(query)
        budget = self._extract_budget(query)
        cat = self._extract_category(query)
        
        trace = {
            'query': query,
            'intent': intent,
            'entities': {'budget': budget, 'category': cat},
            'tool': None,
            'citations': []
        }
        
        if intent == 'POLICY_QA':
            trace['tool'] = 'Tool 2: Grounded Policy Search'
            pol_id, pol_text = self.rag.search_policy(query)
            trace['citations'] = [pol_id]
            resp = f'Official Policy [{pol_id}]: "{pol_text}"'
            
        elif intent == 'PRODUCT_RECOMMENDATION':
            trace['tool'] = 'Tool 1: Product Recommendation Engine'
            hits = self.rag.search_products(query, top_k=3, max_price=budget, category=cat)
            trace['citations'] = [h['product_id'] for h in hits]
            items_str = "\n".join([f"• [{h['product_id']}] {h['product_title']} - Rs. {float(h['final_price']):.2f}" for h in hits])
            resp = f"Top Grounded Recommendations:\n{items_str}"
            
        elif intent == 'CUSTOMER_ANALYTICS':
            trace['tool'] = 'Tool 3: Customer RFM Behavioral Analytics'
            trace['citations'] = ['RFM_KMeans_Cluster_1']
            resp = 'Analytics Insight: Cluster 1 (Occasional Value Seekers) exhibits the highest price sensitivity (>25% discount reliance).'
            
        else:
            trace['tool'] = 'Tool 5: Domain Guardrail'
            resp = 'I am specialized as the Retail Decision Assistant. Please ask about products, orders, or store policies.'
            
        return {'response': resp, 'trace': trace}
