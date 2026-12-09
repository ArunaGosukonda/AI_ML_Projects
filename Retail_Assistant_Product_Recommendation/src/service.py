"""
Framework-independent application service for the Intelligent Retail Decision Assistant.

Loads datasets, builds the RAG engine / agent controller / conversion classifier once
(lazily, on first use) and exposes plain-Python functions that the FastAPI layer in
`api/index.py` wraps as JSON endpoints. Keeping this layer free of web-framework code
means it can be unit-tested and reused from notebooks.
"""
import os
import sys
import json
import time
import math
import threading

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")

_lock = threading.Lock()
_state = {}


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def _first_existing(paths):
    return next((p for p in paths if os.path.exists(p)), None)


def _load_datasets():
    inter_path = _first_existing([
        os.path.join(DATA_DIR, "processed", "clean_interactions.csv"),
        os.path.join(BASE_DIR, "retail_interactions.csv"),
        os.path.join(DATA_DIR, "raw", "retail_interactions.csv"),
    ])
    df_interactions = pd.read_csv(inter_path) if inter_path else pd.DataFrame()

    cat_path = _first_existing([
        os.path.join(DATA_DIR, "processed", "product_catalog.csv"),
        os.path.join(BASE_DIR, "retail_interactions.csv"),
    ])
    df_catalog = pd.read_csv(cat_path).drop_duplicates(subset=['product_id']) if cat_path else pd.DataFrame()

    pol_path = _first_existing([
        os.path.join(BASE_DIR, "retail_policies.json"),
        os.path.join(DATA_DIR, "policies", "retail_policies.json"),
        os.path.join(DATA_DIR, "raw", "retail_policies.json"),
    ])
    policies = {}
    if pol_path:
        with open(pol_path, 'r', encoding='utf-8') as f:
            policies = json.load(f)

    persona_path = os.path.join(OUT_DIR, "cluster_personas.csv")
    df_personas = pd.read_csv(persona_path) if os.path.exists(persona_path) else pd.DataFrame()

    eval_path = os.path.join(OUT_DIR, "evaluation_matrix.csv")
    df_eval = pd.read_csv(eval_path) if os.path.exists(eval_path) else pd.DataFrame()

    cust_path = os.path.join(DATA_DIR, "processed", "customer_profiles.csv")
    df_customers = pd.read_csv(cust_path) if os.path.exists(cust_path) else pd.DataFrame()

    report_path = os.path.join(OUT_DIR, "classification_report.txt")
    report_txt = open(report_path).read() if os.path.exists(report_path) else ""

    return dict(interactions=df_interactions, catalog=df_catalog, policies=policies,
                personas=df_personas, evaluation=df_eval, customers=df_customers,
                classification_report=report_txt)


def get_state():
    """Build (once) and return all shared resources."""
    if _state:
        return _state
    with _lock:
        if _state:
            return _state
        t0 = time.time()
        st = _load_datasets()

        from src.rag_engine import RetailRAGEngine
        from src.agent_controller import RetailAgentController
        prefer_dense = os.environ.get("RAG_BACKEND", "auto") != "sparse"
        rag = RetailRAGEngine(st['catalog'], st['policies'], prefer_dense=prefer_dense)
        st['rag'] = rag
        st['agent'] = RetailAgentController(rag)

        st['classifier'], st['num_cols'], st['cat_cols'] = None, [], []
        try:
            from src.ml_pipeline import build_supervised_pipeline, NUM_COLS, CAT_COLS
            df = st['interactions']
            if not df.empty and 'purchase_flag' in df.columns:
                pipe = build_supervised_pipeline()
                pipe.fit(df[NUM_COLS + CAT_COLS], df['purchase_flag'])
                st['classifier'], st['num_cols'], st['cat_cols'] = pipe, NUM_COLS, CAT_COLS
        except Exception as e:  # pragma: no cover
            st['classifier_error'] = str(e)

        st['boot_ms'] = round((time.time() - t0) * 1000)
        _state.update(st)
        return _state


# ----------------------------------------------------------------------
# JSON helpers
# ----------------------------------------------------------------------
def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, 'item'):
        try:
            return _clean(v.item())
        except Exception:
            return str(v)
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def _records(df, cols=None):
    if df is None or df.empty:
        return []
    d = df if cols is None else df[[c for c in cols if c in df.columns]]
    return _clean(d.to_dict(orient='records'))


PRODUCT_CARD_COLS = ['product_id', 'product_title', 'category', 'sub_category', 'brand',
                     'base_price', 'discount_percent', 'final_price', 'avg_product_rating',
                     'stock_level', 'color', 'recommended_use_case']


# ----------------------------------------------------------------------
# Public operations
# ----------------------------------------------------------------------
def health():
    st = get_state()
    return {
        "status": "ok",
        "rag_backend": st['rag'].backend,
        "classifier_loaded": st['classifier'] is not None,
        "catalog_size": int(len(st['catalog'])),
        "interactions": int(len(st['interactions'])),
        "boot_ms": st['boot_ms'],
    }


def chat(query, gemini_key=None):
    st = get_state()
    t0 = time.time()
    result = st['agent'].run(query)
    response_text, trace = result['response'], result['trace']
    trace['latency_ms'] = round((time.time() - t0) * 1000, 2)
    trace['rag_backend'] = st['rag'].backend

    products = []
    if trace.get('intent') == 'PRODUCT_RECOMMENDATION':
        ents = trace.get('entities', {})
        hits = st['rag'].search_products(query, top_k=3, max_price=ents.get('budget'),
                                         category=ents.get('category'))
        products = _clean([{k: h.get(k) for k in PRODUCT_CARD_COLS + ['_score']} for h in hits])

    key = gemini_key or os.environ.get("GEMINI_API_KEY")
    if key and trace.get('intent') in ('PRODUCT_RECOMMENDATION', 'POLICY_QA'):
        try:
            import google.generativeai as genai
            genai.configure(api_key=key)
            model = genai.GenerativeModel('gemini-1.5-flash')
            citations = ", ".join(trace.get('citations', []))
            prompt = (
                "You are the Intelligent Retail Decision Assistant for an online retail store.\n"
                "Answer the user query based ONLY on the grounded evidence provided below.\n"
                "Rules:\n1. Always ground your claims directly in the retrieved evidence.\n"
                f"2. Explicitly cite the sources ({citations}).\n"
                "3. Maintain a helpful, polite retail tone.\n\n"
                f"Retrieved Grounded Evidence:\n{response_text}\n\nUser Query: {query}\n"
            )
            gen = model.generate_content(prompt)
            if gen and gen.text:
                response_text = gen.text.strip()
                trace['llm_engine'] = 'Google Gemini 1.5 Flash'
        except Exception as e:
            trace['llm_note'] = f"Grounded fallback used (Gemini exception: {e})"

    return {"response": response_text, "trace": _clean(trace), "products": products}


PREDICT_DEFAULTS = {
    'age': 32, 'days_since_last_purchase': 14, 'avg_order_value': 3200, 'total_orders': 6,
    'base_price': 2499, 'discount_percent': 15, 'avg_product_rating': 4.3, 'stock_level': 24,
    'time_on_page': 180, 'added_to_cart': 1, 'wishlist_flag': 0,
    'gender': 'Female', 'city_tier': 'Tier 1', 'income_band': 'Middle', 'occupation': 'Professional',
    'membership_level': 'Silver', 'preferred_channel': 'Mobile App', 'category': 'Shoes',
    'sub_category': 'Casual', 'brand': 'Adidas', 'color': 'Black', 'season': 'All-Season',
    'payment_mode': 'UPI', 'delivery_type': 'Express',
}


def predict(payload):
    st = get_state()
    if st['classifier'] is None:
        raise RuntimeError("Model pipeline is not loaded")
    row = dict(PREDICT_DEFAULTS)
    row.update({k: v for k, v in (payload or {}).items() if k in PREDICT_DEFAULTS})
    row['final_price'] = float(row['base_price']) * (1.0 - float(row['discount_percent']) / 100.0)
    X = pd.DataFrame([row])[st['num_cols'] + st['cat_cols']]
    prob = float(st['classifier'].predict_proba(X)[0][1])
    pred = int(prob >= 0.5)
    if prob >= 0.65:
        band, advice = "high", "High purchase likelihood: the customer displays high intent. Standard checkout flow recommended without unnecessary friction."
    elif prob >= 0.35:
        band, advice = "moderate", "Moderate intent: consider presenting a limited-time coupon or highlighting verified reviews to nudge conversion."
    else:
        band, advice = "low", "Cart abandonment risk: low purchase probability. Trigger an exit-intent banner or remarketing workflow."
    return {"probability": round(prob, 4), "prediction": pred, "final_price": round(row['final_price'], 2),
            "risk": "Low Risk" if prob > 0.6 else "High Abandonment Risk", "band": band, "advice": advice}


PERSONAS_META = [
    {"title": "High-Value Loyalists", "emoji": "💎", "cluster": 0, "share": "26.4%",
     "desc": "Frequent buyers with highest AOV (₹4,310) and lowest recency (18 days). Highly brand loyal.",
     "action": "VIP loyalty tier, exclusive pre-access to new seasonal launches, white-glove support."},
    {"title": "Occasional Value Seekers", "emoji": "🏷️", "cluster": 1, "share": "29.2%",
     "desc": "Highest discount sensitivity (>25% promo reliance), average basket size (₹2,840).",
     "action": "Flash sales, clearance event notifications, personalized bundle discounts."},
    {"title": "At-Risk Dormant", "emoji": "⚠️", "cluster": 2, "share": "21.6%",
     "desc": "Longest dormancy (52+ days since purchase), low order count (3.8 lifetime).",
     "action": "Automated win-back email sequence, 'We miss you' reactivation credits."},
    {"title": "Young Digital Shoppers", "emoji": "📱", "cluster": 3, "share": "22.8%",
     "desc": "Youngest demographic (mean age 24.8), highest digital engagement (210s time on page).",
     "action": "Mobile-first push campaigns, social proof, trend-focused product recommendations."},
]


def personas():
    st = get_state()
    cust = st['customers']
    scatter = _records(cust, ['days_since_last_purchase', 'avg_order_value', 'time_on_page',
                              'total_orders', 'membership_level'])
    return {"summary": _records(st['personas']), "meta": PERSONAS_META, "customers": scatter}


def catalog(category=None, max_price=None, q=None, limit=300):
    st = get_state()
    df = st['catalog']
    if df.empty:
        return {"items": [], "total": 0, "categories": []}
    cats = sorted(df['category'].dropna().unique().tolist())
    f = df
    if category and category != 'All':
        f = f[f['category'] == category]
    if max_price is not None:
        f = f[f['final_price'] <= float(max_price)]
    if q:
        f = f[f['product_title'].str.contains(q, case=False, na=False)]
    return {"items": _records(f.head(int(limit)), PRODUCT_CARD_COLS), "matched": int(len(f)),
            "total": int(len(df)), "categories": cats, "max_price": float(df['final_price'].max())}


def dashboard():
    st = get_state()
    df = st['interactions']
    kpis = {"interactions": int(len(df)),
            "customers": int(df['customer_id'].nunique()) if 'customer_id' in df else None,
            "skus": int(len(st['catalog'])),
            "purchases": int(df['purchase_flag'].sum()) if 'purchase_flag' in df else None}
    kpis["conversion_rate"] = round(100 * kpis["purchases"] / kpis["interactions"], 1) if kpis["purchases"] is not None and kpis["interactions"] else None
    return {"kpis": kpis}


def evaluation():
    st = get_state()
    return {"matrix": _records(st['evaluation']), "classification_report": st['classification_report']}
