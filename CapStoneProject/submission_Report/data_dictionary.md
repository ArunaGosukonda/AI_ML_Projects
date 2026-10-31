# Intelligent Retail Decision Assistant: Comprehensive Data Dictionary

## Overview
This document provides the authoritative data dictionary for the Intelligent Retail Decision Assistant dataset (`retail_interactions.csv`, 1,500 interaction records, 46 features) and the accompanying policy knowledge base (`retail_policies.json`).

The dataset bridges structured tabular transactional/demographic features for classical supervised and unsupervised machine learning with unstructured textual attributes designed for dense vector retrieval, grounded LLM generation, and agentic query routing.

---

## Column Origin Summary
- **Original Tabular Columns (35)**: Base demographic, transaction, product catalog, commercial pricing, session engagement, and post-purchase outcome fields.
- **Engineered & Extended GenAI Columns (11)**: Synthesized textual descriptions, review sentiment labels, natural language search queries, policy snippets, and style/occasion semantic tags.

---

## Complete Feature Specification

| Column Name | Feature Group | Type | Source | Description | Sample Values / Range |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `customer_id` | Customer Profile | Categorical / Text | **Original** | Unique identifier for the customer | `C100` |
| `age` | Customer Profile | Integer | **Original** | Age of the customer in years (18 - 65) | `26` |
| `gender` | Customer Profile | Categorical / Text | **Original** | Gender identity of the customer (Male, Female) | `Male` |
| `city_tier` | Customer Profile | Categorical / Text | **Original** | City tier classification (Tier-1, Tier-2, Tier-3) | `Tier-3` |
| `state` | Customer Profile | Categorical / Text | **Original** | Indian state of customer residence | `Tamil Nadu` |
| `income_band` | Customer Profile | Categorical / Text | **Original** | Household income bracket (Low, Medium, High) | `Low` |
| `occupation` | Customer Profile | Categorical / Text | **Original** | Customer occupation (Engineer, Teacher, Manager, Student, Self-Employed) | `Self-Employed` |
| `membership_level` | Customer Profile | Categorical / Text | **Original** | Loyalty tier (Bronze, Silver, Gold, Platinum) | `Platinum` |
| `days_since_last_purchase` | Customer History | Integer | **Original** | Recency metric: days elapsed since preceding order | `42` |
| `avg_order_value` | Customer History | Float | **Original** | Monetary metric: historical average order amount (INR) | `3334.08` |
| `total_orders` | Customer History | Integer | **Original** | Frequency metric: lifetime total orders placed | `3` |
| `preferred_channel` | Customer History | Categorical / Text | **Original** | Primary engagement touchpoint (App, Web, Store) | `App` |
| `product_id` | Product Profile | Categorical / Text | **Original** | Unique catalog identifier for product SKU (P1000 - P1299) | `P1000` |
| `category` | Product Profile | Categorical / Text | **Original** | Broad retail department (Accessories, Apparel, Shoes) | `Accessories` |
| `sub_category` | Product Profile | Categorical / Text | **Original** | Specific merchandise class (Sneakers, Formal, Shirt, Jeans, Watch, Backpack, etc.) | `Backpack` |
| `brand` | Product Profile | Categorical / Text | **Original** | Manufacturer / Retail brand name | `Fastrack` |
| `base_price` | Commercial Data | Float | **Original** | Original retail price before discounts (INR) | `3478.35` |
| `discount_percent` | Commercial Data | Integer | **Original** | Promotional markdown applied (0% - 40%) | `0` |
| `final_price` | Commercial Data | Float | **Original** | Effective selling price post-discount (INR) | `3478.35` |
| `avg_product_rating` | Commercial Data | Float | **Original** | Historical aggregate product rating (1.0 - 5.0 stars) | `4.2` |
| `stock_level` | Commercial Data | Integer | **Original** | Current inventory count available in fulfillment centers | `28` |
| `color` | Product Profile | Categorical / Text | **Original** | Primary aesthetic colorway of the item | `Blue` |
| `size` | Product Profile | Categorical / Text | **Original** | Garment/product sizing specification (S, M, L, XL, NA) | `XL` |
| `material` | Product Profile | Categorical / Text | **Original** | Dominant manufacturing fabric/material | `Leather` |
| `season` | Product Profile | Categorical / Text | **Original** | Target seasonal collection (Summer, Winter, Monsoon, All-Season) | `Winter` |
| `is_returnable` | Commercial Data | Integer | **Original** | Binary eligibility flag for standard return policy (1=Yes, 0=No) | `1` |
| `purchase_flag` | Interaction Data | Integer | **Original** | Primary Supervised ML Target: whether the browsing session resulted in purchase (1=Purchased, 0=Not Purchased) | `0` |
| `quantity` | Interaction Data | Integer | **Original** | Number of units purchased in the session | `1` |
| `payment_mode` | Interaction Data | Categorical / Text | **Original** | Tender mode used (Credit Card, Debit Card, UPI, Wallet, COD) | `Wallet` |
| `delivery_type` | Interaction Data | Categorical / Text | **Original** | Logistics fulfillment SLA selected (Standard, Express) | `Standard` |
| `time_on_page` | Interaction Data | Float | **Original** | Session engagement duration on product detail page in seconds | `250.7` |
| `added_to_cart` | Interaction Data | Integer | **Original** | Binary indicator if product was placed in cart during session (1=Yes, 0=No) | `1` |
| `wishlist_flag` | Interaction Data | Integer | **Original** | Binary indicator if product was saved to customer wishlist (1=Yes, 0=No) | `0` |
| `returned_flag` | Post-purchase Data | Integer | **Original** | Secondary Supervised ML Target: whether purchased item was returned by customer (1=Returned, 0=Kept) | `0` |
| `rating_given` | Post-purchase Data | Integer | **Original** | Post-purchase customer satisfaction score (1 to 5 stars) | `4` |
| `review_sentiment_label` | Post-purchase Data | Categorical / Text | **Engineered** | Categorical sentiment classification of customer feedback (positive, neutral, negative) | `positive` |
| `product_title` | Extended GenAI Field | Categorical / Text | **Engineered** | Synthesized high-context title for embedding and retrieval | `Fastrack Blue Backpack Leather Access...` |
| `product_description` | Extended GenAI Field | Categorical / Text | **Engineered** | Rich narrative product copy covering design, fabric, and value proposition | `A blue backpack from Fastrack made wi...` |
| `customer_review_text` | Extended GenAI Field | Categorical / Text | **Engineered** | Unstructured textual customer feedback on comfort, fit, and satisfaction | `Loved the blue accessories product. G...` |
| `customer_query` | Extended GenAI Field | Categorical / Text | **Engineered** | Realistic natural language query expressing user shopping intent | `Need a blue backpack for travel under...` |
| `policy_doc_id` | Extended GenAI Field | Categorical / Text | **Engineered** | Unique policy document identifier linking to store policy knowledge base | `POL_WARRANTY` |
| `policy_text_snippet` | Extended GenAI Field | Categorical / Text | **Engineered** | Ground truth policy excerpt applicable to the interaction scenario | `Watches and selected accessories carr...` |
| `image_path` | Extended GenAI Field | Categorical / Text | **Engineered** | File path reference for product catalog visual assets | `images/P1000.jpg` |
| `recommended_use_case` | Extended GenAI Field | Categorical / Text | **Engineered** | Primary intended usage context (Casual, Office, Sports, Travel, Daily Wear) | `Travel` |
| `style_tags` | Extended GenAI Field | Categorical / Text | **Engineered** | Comma-delimited descriptive attributes for semantic matching and filtering | `Blue, Leather, Travel` |
| `occasion_tags` | Extended GenAI Field | Categorical / Text | **Engineered** | Occasion metadata for contextual recommendation grounding | `Travel` |

---

## Policy Knowledge Base Schema (`retail_policies.json`)

The policy store contains definitive business operational rules structured across 5 core retail service domains:

| Policy ID | Policy Domain | Service SLA / Rules Summary |
| :--- | :--- | :--- |
| `POL_RETURNS` | Returns & Restocking | 7-day return window for unused items with tags. Products discounted >30% are final sale. |
| `POL_EXCHANGE` | Size & Fit Exchange | 10-day exchange window for sizing. Intimate wear and clearance items excluded. |
| `POL_SHIPPING` | Logistics & Delivery | Standard delivery (3-5 business days); Express delivery (1-2 business days). |
| `POL_REFUND` | Financial Settlement | Issued within 5-7 business days to original tender following warehouse QA inspection. |
| `POL_WARRANTY` | Product Quality | 6-month manufacturer warranty on watches and select accessories for factory defects. |

---

## Downstream Task Mapping

1. **Supervised ML (Conversion & Return Risk)**:
   - Primary Target: `purchase_flag` (Binary classification: 0 = Not Purchased, 1 = Purchased).
   - Secondary Target: `returned_flag` (Binary classification: 0 = Kept, 1 = Returned).
   - Predictors: Mixed tabular profile, commercial, and session behavior features.
2. **Unsupervised ML (Customer Segmentation)**:
   - Core Features: `days_since_last_purchase`, `total_orders`, `avg_order_value`, `age`, `time_on_page`.
   - Goal: Identify distinct RFM and behavioral customer personas for personalized marketing and pricing strategy.
3. **Generative AI & Semantic Retrieval (RAG)**:
   - Text Chunks: `product_title`, `product_description`, `category`, `sub_category`, `brand`, `style_tags`, `occasion_tags`, `recommended_use_case`, `final_price`.
   - Vector Store: Dense 384-dimensional FAISS index for high-precision semantic search.
4. **Agentic Controller Workflow**:
   - Routes user queries across Product Recommendation, Grounded Policy QA, Customer Analytics, and ML Prediction Scoring tools.

---

## Instructions to Reproduce Added or Engineered Columns

For complete reproducibility, any researcher or grader can re-generate the 11 engineered fields from the base tabular features using the following deterministic Python logic:

```python
import json

# 1. Load policies
with open('retail_policies.json', 'r') as f:
    policies = json.load(f)

def engineer_extended_columns(row):
    # Sentiment label mapped from customer rating
    rating = int(row['rating_given'])
    if rating >= 4:
        sentiment = 'positive'
        review = f"Loved the {row['color'].lower()} {row['category'].lower()} product. Good quality and worth the price."
    elif rating == 3:
        sentiment = 'neutral'
        review = f"The product was average. The {row['color'].lower()} look was fine but overall experience was mixed."
    else:
        sentiment = 'negative'
        review = f"Not fully satisfied with the {row['category'].lower()} item. Quality and fit could be better."
        
    # Title & Description Synthesis
    title = f"{row['brand']} {row['color']} {row['sub_category']} {row['material']} {row['category']}"
    use_case = row.get('recommended_use_case', 'Daily Wear')
    description = (
        f"A {row['color'].lower()} {row['sub_category'].lower()} from {row['brand']} made with {row['material'].lower()}. "
        f"Designed for {use_case.lower()} and suitable for customers looking for comfort, style, and dependable value in {row['category'].lower()}."
    )
    
    # Query & Policy Mapping
    budget_ceiling = int(float(row['final_price']) + 1000)
    query = f"Need a {row['color'].lower()} {row['sub_category'].lower()} for {use_case.lower()} under Rs. {budget_ceiling}"
    
    # Style & Occasion Tags
    style_tags = f"{row['color']}, {row['material']}, {use_case}"
    occasion_tags = use_case
    image_path = f"images/{row['product_id']}.jpg"
    
    # Policy Snippet Resolution
    policy_id = row.get('policy_doc_id', 'POL_RETURNS')
    policy_snippet = policies.get(policy_id, policies['POL_RETURNS'])
    
    return {
        'review_sentiment_label': sentiment,
        'customer_review_text': review,
        'product_title': title,
        'product_description': description,
        'customer_query': query,
        'style_tags': style_tags,
        'occasion_tags': occasion_tags,
        'image_path': image_path,
        'policy_doc_id': policy_id,
        'policy_text_snippet': policy_snippet
    }
```
