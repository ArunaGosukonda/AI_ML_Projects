"""
Supervised Conversion Modeling and Unsupervised RFM Clustering
"""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.cluster import KMeans

NUM_COLS = [
    'age', 'days_since_last_purchase', 'avg_order_value', 'total_orders',
    'base_price', 'discount_percent', 'final_price', 'avg_product_rating',
    'stock_level', 'time_on_page', 'added_to_cart', 'wishlist_flag'
]

CAT_COLS = [
    'gender', 'city_tier', 'income_band', 'occupation', 'membership_level',
    'preferred_channel', 'category', 'sub_category', 'brand',
    'color', 'season', 'payment_mode', 'delivery_type'
]

def build_supervised_pipeline():
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), NUM_COLS),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_COLS)
    ])
    clf = GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=42)
    return Pipeline([('preprocessor', preprocessor), ('classifier', clf)])
