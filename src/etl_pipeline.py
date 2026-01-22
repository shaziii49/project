"""
ETL Pipeline for Data Preprocessing
KDD Phase 2:  Data Preprocessing & Feature Engineering
"""

import pandas as pd
import numpy as np
import re

class ETLPipeline:
    """ETL Pipeline for Structured Resume Data"""
    
    def __init__(self):
        """Initialize ETL pipeline"""
        self.skill_dict = {}
    
    def parse_skills(self, skills_str):
        """Parse skills from comma-separated string"""
        if pd.isna(skills_str):
            return []
        
        if isinstance(skills_str, str):
            skills = [s.strip().lower() for s in skills_str.split(',')]
            return [s for s in skills if s]
        
        return []
    
    def extract_skill_features(self, df):
        """Extract individual skill features"""
        print("\n2️⃣  Extracting skill features...")
        
        # Parse all skills
        all_skills = set()
        df['skills_list'] = df['Skills'].apply(self.parse_skills)
        
        for skills in df['skills_list']: 
            all_skills. update(skills)
        
        self.skill_dict = {skill: f'has_{skill. replace(" ", "_").replace("-", "_")}' 
                           for skill in sorted(all_skills)}
        
        # Create binary features for each skill
        for skill, feature_name in self.skill_dict. items():
            df[feature_name] = df['skills_list'].apply(lambda x: 1 if skill in x else 0)
        
        df['total_skills'] = df['skills_list'].apply(len)
        
        print(f"   ✓ Found {len(all_skills)} unique skills")
        print(f"   ✓ Created {len(self.skill_dict)} skill binary features")
        
        return df
    
    def encode_categorical(self, df):
        """Encode categorical variables"""
        print("\n3️⃣  Encoding categorical features...")
        
        # Education encoding
        education_mapping = {
            'B. Sc': 1, 'B.Tech': 1,  # Bachelor
            'M.Tech': 2,  # Master's
            'MBA': 2,  # Master's
            'PhD': 3  # Doctorate
        }
        
        df['education_level'] = df['Education'].map(education_mapping).fillna(1).astype(int)
        
        # Certifications
        df['has_certification'] = (~df['Certifications'].isna() & 
                                    (df['Certifications'] != 'None')).astype(int)
        
        print(f"   ✓ Education level encoded")
        print(f"   ✓ Certifications binary feature created")
        
        return df
    
    def engineer_features(self, df):
        """Create derived features"""
        print("\n4️⃣  Engineering features...")
        
        # Experience bands
        df['experience_band'] = pd.cut(df['Experience (Years)'], 
                                        bins=[0, 2, 5, 10, 100],
                                        labels=['Entry', 'Junior', 'Mid', 'Senior']).astype(str)
        
        # Salary bands
        df['salary_band'] = pd.qcut(df['Salary Expectation ($)'], 
                                     q=4, 
                                     labels=['Low', 'Medium', 'High', 'Very High']).astype(str)
        
        # Productivity metrics
        df['projects_per_year'] = df['Projects Count'] / (df['Experience (Years)'] + 1)
        df['ai_score_category'] = pd.cut(df['AI Score (0-100)'],
                                          bins=[0, 50, 75, 100],
                                          labels=['Low', 'Medium', 'High']).astype(str)
        
        print(f"   ✓ Experience bands created")
        print(f"   ✓ Salary bands created")
        print(f"   ✓ Productivity metrics calculated")
        
        return df
    
    def handle_missing_values(self, df):
        """Handle missing and problematic values"""
        print("\n5️⃣  Handling missing values...")
        
        # Fill missing certifications
        df['Certifications'] = df['Certifications'].fillna('None')
        
        # Fill numeric columns with 0
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)
        
        print(f"   ✓ Missing values handled")
        
        return df
    
    def process(self, df, target_column='Job Role'):
        """
        Apply complete ETL pipeline
        
        Args:
            df (pd.DataFrame): Input dataset
            target_column (str): Target column for prediction
        
        Returns:
            pd.DataFrame: Processed dataset
        """
        print("\n" + "="*80)
        print("ETL PIPELINE - DATA PREPROCESSING")
        print("="*80)
        
        df_processed = df.copy()
        
        initial_rows = len(df_processed)
        
        # Step 1: Verify target column
        print(f"\n1️⃣  Verifying target column: {target_column}")
        if target_column not in df_processed.columns:
            raise ValueError(f"Target column '{target_column}' not found")
        print(f"   ✓ Target column found with {df_processed[target_column].nunique()} classes")
        
        # Step 2: Extract skills
        df_processed = self.extract_skill_features(df_processed)
        
        # Step 3: Encode categorical
        df_processed = self.encode_categorical(df_processed)
        
        # Step 4: Engineer features
        df_processed = self.engineer_features(df_processed)
        
        # Step 5: Handle missing values
        df_processed = self.handle_missing_values(df_processed)
        
        # Summary
        print("\n" + "="*80)
        print("PREPROCESSING SUMMARY")
        print("="*80)
        print(f"Initial rows: {initial_rows:,}")
        print(f"Final rows: {len(df_processed):,}")
        print(f"Total features created: {len(df_processed. columns) - len(df. columns)}")
        print(f"\n📊 Feature breakdown:")
        print(f"   - Skill features: {len([c for c in df_processed.columns if c.startswith('has_')])}")
        print(f"   - Categorical features: 3 (education, certification, experience)")
        print(f"   - Derived features: 4 (bands + metrics)")
        print(f"   - Total new columns: {len(df_processed.columns)}")
        print(f"\n🎯 Target column: {target_column}")
        print(f"   Classes: {df_processed[target_column].nunique()}")
        print(f"   Distribution:\n{df_processed[target_column].value_counts()}")
        
        return df_processed