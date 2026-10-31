"""
Data Ingestion and Preprocessing Utilities
"""
import os
import json
import pandas as pd

def load_data(base_dir='.'):
    csv_candidates = [
        os.path.join(base_dir, 'retail_interactions.csv'),
        os.path.join(base_dir, 'data/raw/retail_interactions.csv'),
        os.path.join(base_dir, 'data/processed/clean_interactions.csv'),
        os.path.join(base_dir, 'submission_Report/retail_interactions.csv')
    ]
    json_candidates = [
        os.path.join(base_dir, 'retail_policies.json'),
        os.path.join(base_dir, 'data/raw/retail_policies.json'),
        os.path.join(base_dir, 'data/policies/retail_policies.json'),
        os.path.join(base_dir, 'submission_Report/retail_policies.json')
    ]
    
    csv_file = next((p for p in csv_candidates if os.path.exists(p)), None)
    json_file = next((p for p in json_candidates if os.path.exists(p)), None)
    
    if not csv_file or not json_file:
        raise FileNotFoundError('Could not find retail_interactions.csv or retail_policies.json.')
        
    df = pd.read_csv(csv_file)
    with open(json_file, 'r', encoding='utf-8') as f:
        policies = json.load(f)
        
    return df, policies
