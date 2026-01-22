# """
# Data Loading and Inspection Utilities
# KDD Phase 1: Data Selection
# """

# import pandas as pd
# import numpy as np

# def load_dataset(file_path):
#     """Load resume dataset from CSV"""
#     print(f"Loading dataset from: {file_path}")
    
#     encodings = ['utf-8', 'latin-1', 'ISO-8859-1']
    
#     for encoding in encodings:
#         try:
#             df = pd.read_csv(file_path, encoding=encoding)
#             print(f"✓ Dataset loaded with {encoding} encoding")
#             print(f"  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
#             return df
#         except:
#             continue
    
#     raise ValueError("Could not load dataset")

# def inspect_dataset(df):
#     """Comprehensive dataset inspection"""
#     print("\n" + "="*80)
#     print("DATASET INSPECTION")
#     print("="*80)
    
#     print(f"\n1. Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
#     print("\n2. Columns:")
#     for col in df.columns:
#         print(f"  {col:<30} {str(df[col].dtype):<15} Non-null: {df[col].notna().sum():,}")
    
#     print("\n3. Missing Values:")
#     missing = df.isnull().sum()
#     if missing.sum() > 0:
#         for col in missing[missing > 0].index:
#             print(f"  {col}: {missing[col]:,} ({missing[col]/len(df)*100:.2f}%)")
#     else:
#         print("  ✓ No missing values")
    
#     print(f"\n4. Duplicates: {df.duplicated().sum():,}")
    
#     print("\n5. First 3 rows:")
#     print(df.head(3))
    
#     return {
#         'shape': df.shape,
#         'columns': df.columns.tolist(),
#         'missing': missing.to_dict()
#     }

# def auto_detect_columns(df):
#     """Auto-detect resume and category columns"""
#     text_column = None
#     category_column = None
    
#     text_keywords = ['resume', 'text', 'description', 'cv', 'content']
#     for col in df.columns:
#         if any(kw in col.lower() for kw in text_keywords):
#             text_column = col
#             break
    
#     cat_keywords = ['category', 'label', 'job', 'role', 'class']
#     for col in df.columns:
#         if any(kw in col.lower() for kw in cat_keywords):
#             category_column = col
#             break
    
#     print(f"\nAuto-detected:")
#     print(f"  Text: {text_column}")
#     print(f"  Category: {category_column}")
    
#     return text_column, category_column
























"""
Data Loading and Inspection Utilities
KDD Phase 1: Data Selection & Understanding
"""

import pandas as pd
import numpy as np

def load_dataset(file_path):
    """Load resume dataset from CSV"""
    print(f"Loading dataset from:  {file_path}")
    
    encodings = ['utf-8', 'latin-1', 'ISO-8859-1']
    
    for encoding in encodings:
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            print(f"✓ Dataset loaded with {encoding} encoding")
            print(f"  Shape: {df.shape[0]: ,} rows × {df.shape[1]} columns")
            return df
        except: 
            continue
    
    raise ValueError("Could not load dataset")

def inspect_dataset(df):
    """Comprehensive dataset inspection"""
    print("\n" + "="*80)
    print("DATASET INSPECTION - PHASE 1")
    print("="*80)
    
    print(f"\n📊 Shape: {df.shape[0]: ,} rows × {df.shape[1]} columns")
    
    print("\n📋 Columns:")
    print("-" * 80)
    for col in df.columns:
        dtype = str(df[col].dtype)
        non_null = df[col].notna().sum()
        null_pct = (df[col].isna().sum() / len(df) * 100)
        unique = df[col].nunique()
        print(f"  {col: <25} {dtype:<12} Non-null: {non_null: <6} Unique: {unique:<6}")
    
    print("\n⚠️  Missing Values:")
    print("-" * 80)
    missing = df.isnull().sum()
    if missing.sum() > 0:
        for col in missing[missing > 0].index:
            print(f"  {col}:  {missing[col]: ,} ({missing[col]/len(df)*100:.2f}%)")
    else:
        print("  ✓ No missing values found")
    
    print(f"\n🔄 Duplicates: {df.duplicated().sum():,}")
    
    print("\n📄 First 3 Rows:")
    print("-" * 80)
    print(df.head(3).to_string())
    
    print("\n📊 Numeric Summary:")
    print("-" * 80)
    print(df.describe())
    
    return {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'missing': missing. to_dict(),
        'dtypes': df.dtypes. to_dict()
    }

def auto_detect_columns(df):
    """Auto-detect target and feature columns"""
    print("\n🔍 Auto-detecting columns...")
    
    # Look for target column (category/label)
    target_keywords = ['role', 'job', 'position', 'title', 'category', 'class', 'label', 'decision']
    target_column = None
    
    for col in df.columns:
        if any(kw in col.lower() for kw in target_keywords):
            target_column = col
            break
    
    if target_column:
        print(f"  ✓ Target Column: {target_column} ({df[target_column].nunique()} categories)")
    
    return target_column