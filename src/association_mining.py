"""
Association Rule Mining Module
KDD Phase 4: Data Mining - Pattern Discovery
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations

class SkillAssociationMiner:
    """Association Rule Mining for Skill Patterns"""
    
    def __init__(self, min_support=0.05, min_confidence=0.5):
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.patterns = []
        self.rules = []
    
    def build_cooccurrence_matrix(self, df):
        """Build skill co-occurrence matrix"""
        print("Building co-occurrence matrix...")
        
        skill_cols = [c for c in df.columns if c.startswith('has_')]
        
        if len(skill_cols) == 0:
            print("⚠ No skill features found")
            return None
        
        skill_matrix = df[skill_cols].astype(int)
        cooccurrence = skill_matrix.T.dot(skill_matrix)
        
        skill_names = [c.replace('has_', '').upper() for c in skill_cols]
        matrix_df = pd.DataFrame(cooccurrence, index=skill_names, columns=skill_names)
        
        print(f"✓ Matrix created: {len(skill_names)}×{len(skill_names)}")
        return matrix_df
    
    def find_frequent_patterns(self, df, max_size=3):
        """Find frequent skill patterns"""
        print(f"Finding patterns (min_support={self.min_support})...")
        
        skill_cols = [c for c in df.columns if c.startswith('has_')]
        n_resumes = len(df)
        
        for size in range(1, max_size + 1):
            if size == 1:
                for skill in skill_cols:
                    support = df[skill].sum() / n_resumes
                    if support >= self.min_support:
                        self.patterns.append({
                            'pattern': (skill.replace('has_', ''),),
                            'support': support,
                            'count': int(df[skill].sum())
                        })
            else:
                for combo in combinations(skill_cols, size):
                    mask = df[list(combo)].all(axis=1)
                    count = mask.sum()
                    support = count / n_resumes
                    
                    if support >= self.min_support:
                        pattern_name = tuple(c.replace('has_', '') for c in combo)
                        self.patterns.append({
                            'pattern': pattern_name,
                            'support': support,
                            'count': int(count)
                        })
        
        self.patterns.sort(key=lambda x: x['support'], reverse=True)
        print(f"✓ Found {len(self.patterns)} frequent patterns")
        return self.patterns
    
    def generate_rules(self):
        """Generate association rules"""
        print(f"Generating rules (min_confidence={self.min_confidence})...")
        
        for pattern in self.patterns:
            if len(pattern['pattern']) >= 2:
                for i in range(1, len(pattern['pattern'])):
                    for antecedent in combinations(pattern['pattern'], i):
                        consequent = tuple(set(pattern['pattern']) - set(antecedent))
                        
                        ant_pattern = next((p for p in self.patterns if p['pattern'] == antecedent), None)
                        
                        if ant_pattern:
                            confidence = pattern['support'] / ant_pattern['support']
                            
                            if confidence >= self.min_confidence:
                                cons_pattern = next((p for p in self.patterns if p['pattern'] == consequent), None)
                                
                                if cons_pattern:
                                    lift = confidence / cons_pattern['support']
                                    
                                    self.rules.append({
                                        'antecedent': antecedent,
                                        'consequent': consequent,
                                        'support': pattern['support'],
                                        'confidence': confidence,
                                        'lift': lift
                                    })
        
        self.rules.sort(key=lambda x: x['lift'], reverse=True)
        print(f"✓ Generated {len(self.rules)} rules")
        return self.rules
    
    def display_top_patterns(self, top_n=10):
        """Display top patterns"""
        print(f"\nTop {top_n} Frequent Patterns:")
        print("="*70)
        
        for i, p in enumerate(self.patterns[:top_n], 1):
            skills = ' + '.join(p['pattern'])
            print(f"{i}. {skills}")
            print(f"   Support: {p['support']:.2%} ({p['count']:,} resumes)\n")
    
    def display_top_rules(self, top_n=10):
        """Display top rules"""
        print(f"\nTop {top_n} Association Rules:")
        print("="*70)
        
        for i, r in enumerate(self.rules[:top_n], 1):
            ant = ' + '.join(r['antecedent'])
            con = ' + '.join(r['consequent'])
            
            print(f"{i}. {ant} → {con}")
            print(f"   Support: {r['support']:.2%}")
            print(f"   Confidence: {r['confidence']:.2%}")
            print(f"   Lift: {r['lift']:.2f}")
            if r['lift'] > 1.5:
                print(f"   💡 Strong positive correlation")
            print()
    
    def visualize_cooccurrence(self, matrix_df, save_path='cooccurrence.png'):
        """Visualize co-occurrence matrix"""
        if matrix_df is None:
            return
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(matrix_df, annot=True, fmt='d', cmap='YlOrRd', 
                    square=True, cbar_kws={'label': 'Co-occurrence Count'})
        plt.title('Skill Co-occurrence Matrix', fontweight='bold', fontsize=14)
        plt.xlabel('Skills', fontweight='bold')
        plt.ylabel('Skills', fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return plt.gcf()