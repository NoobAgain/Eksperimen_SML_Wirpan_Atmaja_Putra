import pandas as pd
import numpy as np
import os

def load_data(file_path):
    """Load dataset dari file CSV"""
    return pd.read_csv(file_path)

def preprocess_data(df):
    """Preprocess dataset untuk training"""
    # Aggregasi per anime
    df_agg = df.groupby('English_Name').agg({
        'Score': 'mean',
        'Votes': 'sum',
        'Favourites_count': 'first',
        'Popularity_ranking': 'first'
    }).reset_index()
    
    return df_agg

def save_preprocessed_data(df, output_path):
    """Simpan data yang sudah dipreprocess"""
    df.to_csv(output_path, index=False)
    print(f'✅ Data disimpan ke {output_path}')

if __name__ == "__main__":
    # Load data
    df = load_data('../dataset_raw/Votes_2021_11_27.csv')
    print(f'Data loaded: {len(df)} rows')
    
    # Preprocess
    df_preprocessed = preprocess_data(df)
    print(f'Data preprocessed: {len(df_preprocessed)} rows')
    
    # Save
    save_preprocessed_data(df_preprocessed, 'anime_preprocessing.csv')
