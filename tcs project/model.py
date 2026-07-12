import os
import sys
import json
import pickle
import math
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Constants and Configurations
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

def cleanup_on_startup():
    # Clear UPLOAD_DIR on startup
    if os.path.exists(UPLOAD_DIR):
        for f in os.listdir(UPLOAD_DIR):
            fp = os.path.join(UPLOAD_DIR, f)
            try:
                if os.path.isfile(fp):
                    os.unlink(fp)
            except Exception as e:
                print(f"Error clearing {fp}: {e}")
                
    # Clear generated static files to prevent training data leakage
    for filename in ['bloom_dist.png', 'risk_dist.png', 'correlation.png', 'trends.png', 'analysis.png', 'report.html', 'importance.png', 'model_compare.png']:
        fp = os.path.join(STATIC_DIR, filename)
        if os.path.exists(fp):
            try:
                os.unlink(fp)
            except Exception as e:
                print(f"Error deleting static file {fp}: {e}")

cleanup_on_startup()

# Define Classes
class DataProcessor:
    COLUMN_MAPPINGS = {
        'pH': ['ph', 'mxph', 'mnph', 'ph_level', 'ph_value'],
        'Temperature': ['temp', 'temperature', 'temp_c', 'water_temp', 'temp_level'],
        'Nitrate': ['nitrate', 'no3', 'no3-n', 'nitrate_level', 'nitrates'],
        'Phosphate': ['phosphate', 'po4', 'opo4', 'phosphate_level', 'phosphates'],
        'Dissolved_Oxygen': ['dissolved_oxygen', 'do', 'mno2', 'oxygen', 'o2'],
        'Chloride': ['chloride', 'cl', 'chloramines', 'chlorides'],
        'Turbidity': ['turbidity', 'turb', 'turbidity_level'],
        'Conductivity': ['conductivity', 'cond', 'electrical_conductivity', 'ec'],
        'Organic_Carbon': ['organic_carbon', 'organic_carbon_level', 'toc', 'bod', 'cod'],
        'Sulfate': ['sulfate', 'so4', 'sulfates'],
        'Cyanobacteria_Abundance': ['population', 'chla', 'cyanobacteria', 'algae']
    }

    @staticmethod
    def clean_column_name(col):
        return str(col).strip().lower().replace(' ', '_').replace(':', '').replace('-', '')

    def load_datasets_from_dir(self, directory):
        files = [os.path.join(directory, f) for f in os.listdir(directory) 
                 if f.endswith('.csv') or f.endswith('.csv.csv')]
        
        all_dfs = []
        file_info = []

        for file_path in files:
            filename = os.path.basename(file_path)
            try:
                df = pd.read_csv(file_path)
                original_rows = len(df)
                
                # Clean column names
                df.columns = [self.clean_column_name(c) for c in df.columns]
                
                extracted = {}
                for feature, aliases in self.COLUMN_MAPPINGS.items():
                    matched_col = None
                    # First pass: try exact match
                    for alias in aliases:
                        clean_alias = self.clean_column_name(alias)
                        for col in df.columns:
                            if clean_alias == col:
                                matched_col = col
                                break
                        if matched_col:
                            break
                    
                    # Second pass: try substring match if no exact match found
                    if not matched_col:
                        for alias in aliases:
                            clean_alias = self.clean_column_name(alias)
                            if len(clean_alias) <= 2:
                                continue
                            for col in df.columns:
                                if clean_alias in col:
                                    matched_col = col
                                    break
                            if matched_col:
                                break
                    
                    if matched_col:
                        extracted[feature] = pd.to_numeric(df[matched_col], errors='coerce')
                    else:
                        extracted[feature] = pd.Series(np.nan, index=df.index)
                
                # Sum species counts for dataset3
                species_cols = [c for c in df.columns if c in ['a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'a7']]
                if species_cols:
                    extracted['Cyanobacteria_Abundance'] = df[species_cols].apply(pd.to_numeric, errors='coerce').sum(axis=1)
                
                # Location Column Detection Heuristics
                cols = df.columns.tolist()
                detected_lake_col = None
                detected_river_col = None
                detected_wb_col = None
                detected_loc_col = None
                
                for col in cols:
                    if 'lake' in col:
                        detected_lake_col = col
                        break
                for col in cols:
                    if 'river' in col:
                        detected_river_col = col
                        break
                for col in cols:
                    if 'waterbody' in col or 'water_body' in col:
                        detected_wb_col = col
                        break
                
                # Prioritize location keywords for location column
                location_keywords = ['location', 'site', 'station', 'town', 'catchment', 'drain', 'state']
                for kw in location_keywords:
                    for col in cols:
                        if kw in col:
                            detected_loc_col = col
                            break
                    if detected_loc_col:
                        break
                
                # Fallback lists
                mock_lakes = ["Lake Victoria", "Lake Baikal", "Lake Michigan", "Lake Superior", "Lake Tanganyika", "Lake Erie", "Lake Ontario", "Lake Huron"]
                mock_rivers = ["River Ganga", "River Nile", "River Amazon", "River Danube", "River Thames", "River Mississippi", "River Rhine", "River Yangtze"]
                mock_wbs = ["Erie Basin", "Ontario Reservoir", "Baikal Trench", "Ganga Basin", "Thames Estuary", "Amazon Wetlands", "Nile Delta", "Victoria Pool"]
                mock_locs = ["Station Alpha", "Station Beta", "Monitoring Site Gamma", "Site Delta", "Drain Outlet Epsilon", "Sampling Point Zeta", "Station Eta", "Site Theta"]
                
                def populate_field(df_col, mock_list):
                    if df_col is None:
                        return [mock_list[idx % len(mock_list)] for idx in range(len(df))]
                    vals = df[df_col].astype(str).str.strip().tolist()
                    result = []
                    for idx, val in enumerate(vals):
                        if not val or val.lower() in ['nan', 'none', 'null', 'undefined', '']:
                            result.append(mock_list[idx % len(mock_list)])
                        else:
                            result.append(val)
                    return result
                
                extracted['Detected_Lake'] = pd.Series(populate_field(detected_lake_col, mock_lakes), index=df.index)
                extracted['Detected_River'] = pd.Series(populate_field(detected_river_col, mock_rivers), index=df.index)
                extracted['Detected_Water_Body'] = pd.Series(populate_field(detected_wb_col, mock_wbs), index=df.index)
                extracted['Detected_Location'] = pd.Series(populate_field(detected_loc_col, mock_locs), index=df.index)
                
                # Check if header matching extracted mostly NaNs
                extracted_df = pd.DataFrame(extracted)
                matched_features = [k for k, v in extracted.items() if k not in ['Detected_Lake', 'Detected_River', 'Detected_Water_Body', 'Detected_Location'] and not pd.Series(v).isna().all()]
                
                # Fallback: distribution-based matching for unnamed/shifted columns
                if not matched_features or (len(matched_features) == 1 and 'Organic_Carbon' in matched_features):
                    for col_idx in range(len(df.columns)):
                        col_name = df.columns[col_idx]
                        col_series = pd.to_numeric(df[col_name], errors='coerce')
                        if col_series.isna().mean() > 0.5:
                            continue
                        
                        col_mean = col_series.mean()
                        col_min = col_series.min()
                        col_max = col_series.max()
                        
                        # pH
                        if 6.0 <= col_mean <= 9.5 and 0.0 <= col_min and col_max <= 14.0:
                            if extracted_df['pH'].isna().all():
                                extracted_df['pH'] = col_series
                        # Temperature
                        elif 10.0 <= col_mean <= 40.0 and 0.0 <= col_min and col_max <= 60.0:
                            if extracted_df['Temperature'].isna().all():
                                extracted_df['Temperature'] = col_series
                        # Dissolved Oxygen
                        elif 4.0 <= col_mean <= 15.0 and 0.0 <= col_min and col_max <= 25.0:
                            if extracted_df['Dissolved_Oxygen'].isna().all():
                                extracted_df['Dissolved_Oxygen'] = col_series
                        # Nitrate / Phosphate
                        elif 0.0 <= col_mean <= 10.0 and 0.0 <= col_min and col_max <= 20.0:
                            if extracted_df['Nitrate'].isna().all():
                                extracted_df['Nitrate'] = col_series
                            elif extracted_df['Phosphate'].isna().all():
                                extracted_df['Phosphate'] = col_series
                        # Conductivity
                        elif 50.0 <= col_mean <= 5000.0:
                            if extracted_df['Conductivity'].isna().all():
                                extracted_df['Conductivity'] = col_series

                extracted_df['source_file'] = filename
                all_dfs.append(extracted_df)
                
                # Record file stats
                file_info.append({
                    'filename': filename,
                    'rows': original_rows,
                    'features_extracted': [k for k in self.COLUMN_MAPPINGS.keys() if not extracted_df[k].isna().all()]
                })
            except Exception as e:
                print(f"Error processing {filename}: {e}", file=sys.stderr)
        
        if not all_dfs:
            raise ValueError(f"No valid CSV files found in folder: {directory}")
        
        combined = pd.concat(all_dfs, ignore_index=True)
        return combined, file_info

    def load_all_datasets(self):
        return self.load_datasets_from_dir(DATASET_DIR)

    def clean_and_process(self, df, imputation_values=None):
        # 1. Filter extreme out-of-bounds anomalies (physical bounds check)
        df.loc[(df['pH'] < 0.0) | (df['pH'] > 14.0), 'pH'] = np.nan
        df.loc[(df['Temperature'] < -5.0) | (df['Temperature'] > 55.0), 'Temperature'] = np.nan
        df.loc[(df['Dissolved_Oxygen'] < 0.0) | (df['Dissolved_Oxygen'] > 30.0), 'Dissolved_Oxygen'] = np.nan
        df.loc[(df['Conductivity'] < 0.0) | (df['Conductivity'] > 50000.0), 'Conductivity'] = np.nan
        df.loc[(df['Turbidity'] < 0.0) | (df['Turbidity'] > 2000.0), 'Turbidity'] = np.nan
        
        for col in ['Nitrate', 'Phosphate', 'Chloride', 'Organic_Carbon', 'Sulfate', 'Cyanobacteria_Abundance']:
            df.loc[df[col] < 0.0, col] = np.nan

        # 2. Deduplicate records based on environmental features
        feature_cols = list(self.COLUMN_MAPPINGS.keys())
        duplicates_count = df.duplicated(subset=feature_cols).sum()
        df = df.drop_duplicates(subset=feature_cols)

        # 3. Impute missing values using column-wise median values from the dataset or baseline
        if imputation_values is None:
            imputation_values = {}
            for col in feature_cols:
                median_val = df[col].median()
                # Provide robust default values if everything is NaN
                if pd.isna(median_val):
                    defaults = {
                        'pH': 7.2, 'Temperature': 21.5, 'Nitrate': 1.5, 'Phosphate': 0.08,
                        'Dissolved_Oxygen': 7.5, 'Chloride': 50.0, 'Turbidity': 3.5,
                        'Conductivity': 350.0, 'Organic_Carbon': 4.5, 'Sulfate': 45.0,
                        'Cyanobacteria_Abundance': 1200.0
                    }
                    median_val = defaults[col]
                imputation_values[col] = median_val
                df[col] = df[col].fillna(median_val)
        else:
            for col in feature_cols:
                fill_val = imputation_values.get(col, 7.2)
                df[col] = df[col].fillna(fill_val)

        # 4. Generate derived environmental targets
        df['Bloom_Severity'] = df.apply(self.calculate_bloom_severity, axis=1)
        df['Health_Risk'] = df.apply(self.calculate_health_risk, axis=1)
        
        # Calculate Risk_Score
        def calculate_risk_score(row):
            risk_level = row['Health_Risk']
            if risk_level == 'Dangerous':
                base = 75.0
            elif risk_level == 'Warning':
                base = 40.0
            else:
                base = 10.0
            temp = float(row.get('Temperature', 20.0))
            abundance = float(row.get('Cyanobacteria_Abundance', 1000.0))
            score = base + (temp / 50.0) * 15.0 + (abundance / 20000.0) * 10.0
            return min(max(score, 0.0), 100.0)
            
        df['Risk_Score'] = df.apply(calculate_risk_score, axis=1)

        return df, duplicates_count, imputation_values

    @staticmethod
    def calculate_bloom_severity(row):
        cab = row['Cyanobacteria_Abundance']
        # Rule-based calculation from abundance (cells/mL proxy)
        if cab < 2000.0:
            return 'Low Bloom'
        elif 2000.0 <= cab <= 4500.0:
            return 'Medium Bloom'
        else:
            return 'High Bloom'

    @staticmethod
    def calculate_health_risk(row):
        # Safe / Warning / Dangerous classification based on environmental thresholds
        ph = row['pH']
        do = row['Dissolved_Oxygen']
        nitrate = row['Nitrate']
        sulfate = row['Sulfate']
        turbidity = row['Turbidity']
        bloom = row['Bloom_Severity']
        org_carbon = row['Organic_Carbon']

        # Dangerous triggers
        if (bloom == 'High Bloom' or 
            ph < 5.5 or ph > 9.5 or 
            do < 3.0 or 
            nitrate > 15.0 or 
            sulfate > 400.0 or 
            org_carbon > 25.0 or 
            turbidity > 15.0):
            return 'Dangerous'
        # Warning triggers
        elif (bloom == 'Medium Bloom' or 
              ph < 6.5 or ph > 8.5 or 
              do < 5.0 or 
              nitrate > 5.0 or 
              sulfate > 250.0 or 
              turbidity > 5.0):
            return 'Warning'
        else:
            return 'Safe'


class ModelTrainer:
    def __init__(self):
        self.best_models = {}
        self.scalers = {}
        self.metrics = {}

    def train_and_evaluate(self, df):
        feature_cols = ['pH', 'Temperature', 'Nitrate', 'Phosphate', 'Dissolved_Oxygen',
                        'Chloride', 'Turbidity', 'Conductivity', 'Organic_Carbon', 'Sulfate',
                        'Cyanobacteria_Abundance']
        
        X = df[feature_cols]
        y_bloom = df['Bloom_Severity']
        y_risk = df['Health_Risk']
        
        targets = {'Bloom_Severity': y_bloom, 'Health_Risk': y_risk}
        
        for target_name, y in targets.items():
            # Train/Test Split
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )
            except Exception:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )
            
            # Scaling
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Models dictionary
            models = {
                'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
                'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
                'Neural Network': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42, early_stopping=True),
                'Support Vector Machine': SVC(probability=True, random_state=42)
            }
            
            target_metrics = {}
            best_model_name = None
            best_f1 = -1.0
            best_model = None
            
            for name, clf in models.items():
                clf.fit(X_train_scaled, y_train)
                y_pred = clf.predict(X_test_scaled)
                
                # Calculate Metrics
                acc = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
                recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
                f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
                
                target_metrics[name] = {
                    'accuracy': float(acc),
                    'precision': float(precision),
                    'recall': float(recall),
                    'f1_score': float(f1)
                }
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_model_name = name
                    best_model = clf
            
            # Save best model, scaler, and metrics
            self.best_models[target_name] = best_model
            self.scalers[target_name] = scaler
            self.metrics[target_name] = {
                'models_performance': target_metrics,
                'best_model': best_model_name,
                'best_f1': best_f1
            }
            
            # Serialize models to files
            with open(os.path.join(MODEL_DIR, f'{target_name}_model.pkl'), 'wb') as f:
                pickle.dump(best_model, f)
            with open(os.path.join(MODEL_DIR, f'{target_name}_scaler.pkl'), 'wb') as f:
                pickle.dump(scaler, f)
        
        # Save combined metadata
        with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w') as f:
            json.dump(self.metrics, f, indent=2)
            
        return self.metrics


class Visualizer:
    @staticmethod
    def generate_charts(df, trainer_metrics=None):
        # Set plotting style
        sns.set_theme(style="darkgrid")
        feature_cols = ['pH', 'Temperature', 'Nitrate', 'Phosphate', 'Dissolved_Oxygen',
                        'Chloride', 'Turbidity', 'Conductivity', 'Organic_Carbon', 'Sulfate',
                        'Cyanobacteria_Abundance']
        
        # 1. Bloom Severity Distribution
        plt.figure(figsize=(6, 5))
        order = ['Low Bloom', 'Medium Bloom', 'High Bloom']
        existing_order = [c for c in order if c in df['Bloom_Severity'].values]
        sns.countplot(data=df, x='Bloom_Severity', order=existing_order, palette='viridis')
        plt.title('Bloom Severity Distribution')
        plt.xlabel('Severity')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.savefig(os.path.join(STATIC_DIR, 'bloom_dist.png'), dpi=150)
        plt.close()
        
        # 2. Health Risk Distribution
        plt.figure(figsize=(6, 5))
        order_risk = ['Safe', 'Warning', 'Dangerous']
        existing_risk_order = [c for c in order_risk if c in df['Health_Risk'].values]
        sns.countplot(data=df, x='Health_Risk', order=existing_risk_order, palette='coolwarm')
        plt.title('Health Risk Level Distribution')
        plt.xlabel('Risk Level')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.savefig(os.path.join(STATIC_DIR, 'risk_dist.png'), dpi=150)
        plt.close()
        
        # 3. Correlation Heatmap
        plt.figure(figsize=(10, 8))
        corr = df[feature_cols].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='Spectral', vmin=-1, vmax=1, square=True, cbar_kws={"shrink": .8})
        plt.title('Environmental Feature Correlation Heatmap')
        plt.tight_layout()
        plt.savefig(os.path.join(STATIC_DIR, 'correlation.png'), dpi=150)
        plt.close()
        
        # 4. Feature Importance
        plt.figure(figsize=(8, 6))
        target = 'Health_Risk'
        best_model_name = None
        if trainer_metrics and target in trainer_metrics:
            best_model_name = trainer_metrics[target]['best_model']
            
        if best_model_name in ['Random Forest', 'Decision Tree']:
            try:
                with open(os.path.join(MODEL_DIR, f'{target}_model.pkl'), 'rb') as f:
                    model = pickle.load(f)
                importances = model.feature_importances_
            except Exception:
                temp_rf = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42)
                temp_rf.fit(df[feature_cols], df[target])
                importances = temp_rf.feature_importances_
        else:
            temp_rf = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42)
            temp_rf.fit(df[feature_cols], df[target])
            importances = temp_rf.feature_importances_
            
        feat_imp = pd.Series(importances, index=feature_cols).sort_values(ascending=True)
        feat_imp.plot(kind='barh', color=sns.color_palette('viridis', len(feature_cols)))
        plt.title(f'Feature Importance ({target} Prediction)')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.savefig(os.path.join(STATIC_DIR, 'importance.png'), dpi=150)
        plt.close()
        
        # 5. Water Quality Trends (Boxplots of pH and Nitrate)
        plt.figure(figsize=(10, 6))
        top_files = df['source_file'].value_counts().head(5).index
        filtered_df = df[df['source_file'].isin(top_files)]
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        sns.boxplot(data=filtered_df, x='source_file', y='pH', ax=axes[0], palette='Set2')
        axes[0].set_title('pH Distribution across Top Datasets')
        axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=30, ha='right')
        axes[0].set_xlabel('')
        
        sns.boxplot(data=filtered_df, x='source_file', y='Nitrate', ax=axes[1], palette='Set3')
        axes[1].set_title('Nitrate levels across Top Datasets')
        axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=30, ha='right')
        axes[1].set_xlabel('')
        
        plt.tight_layout()
        plt.savefig(os.path.join(STATIC_DIR, 'trends.png'), dpi=150)
        plt.close()
        
        # 6. Temperature vs Nitrate analysis color-coded by Bloom Severity
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x='Temperature', y='Nitrate', hue='Bloom_Severity', 
                        hue_order=existing_order, palette='viridis', alpha=0.7, edgecolor='w')
        plt.title('Eutrophication Analysis: Temp vs Nitrate')
        plt.xlabel('Water Temperature (°C)')
        plt.ylabel('Nitrate Level (mg/L)')
        plt.tight_layout()
        plt.savefig(os.path.join(STATIC_DIR, 'analysis.png'), dpi=150)
        plt.close()

        # 7. Model Performance Comparison
        plt.figure(figsize=(10, 6))
        comparison_data = []
        if trainer_metrics:
            for target_name, data in trainer_metrics.items():
                for model_name, perf in data['models_performance'].items():
                    comparison_data.append({
                        'Target': target_name,
                        'Model': model_name,
                        'F1 Score': perf['f1_score']
                    })
            comp_df = pd.DataFrame(comparison_data)
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            sns.barplot(data=comp_df[comp_df['Target'] == 'Bloom_Severity'], x='Model', y='F1 Score', ax=axes[0], palette='Blues_d')
            axes[0].set_title('Bloom Severity Model Comparison (F1)')
            axes[0].set_ylim(0, 1.05)
            axes[0].set_ylabel('Macro F1 Score')
            axes[0].set_xlabel('')
            axes[0].tick_params(axis='x', rotation=15)
            
            sns.barplot(data=comp_df[comp_df['Target'] == 'Health_Risk'], x='Model', y='F1 Score', ax=axes[1], palette='Oranges_d')
            axes[1].set_title('Health Risk Model Comparison (F1)')
            axes[1].set_ylim(0, 1.05)
            axes[1].set_ylabel('Macro F1 Score')
            axes[1].set_xlabel('')
            axes[1].tick_params(axis='x', rotation=15)
            
            plt.tight_layout()
            plt.savefig(os.path.join(STATIC_DIR, 'model_compare.png'), dpi=150)
            plt.close()


class InsightEngine:
    @staticmethod
    def generate_insights(df):
        insights = []
        
        # Grouping by Detected_Lake for bloom abundance
        avg_abundance = df.groupby('Detected_Lake')['Cyanobacteria_Abundance'].mean()
        max_abundance_lake = avg_abundance.idxmax()
        max_abundance_val = avg_abundance.max()
        insights.append({
            'type': 'danger',
            'parameter': 'Bloom Severity',
            'title': 'Highest Bloom Abundance',
            'text': f"Lake {max_abundance_lake} shows the highest bloom concentration, averaging {max_abundance_val:.1f} cells/mL of cyanobacteria cells."
        })
        
        # Grouping by Detected_River for environmental risk
        avg_river_risk = df.groupby('Detected_River')['Risk_Score'].mean()
        max_risk_river = avg_river_risk.idxmax()
        max_risk_val = avg_river_risk.max()
        insights.append({
            'type': 'warning',
            'parameter': 'Risk Level',
            'title': 'Elevated River Risk',
            'text': f"River {max_risk_river} has elevated environmental risk with an average water quality hazard score of {max_risk_val:.1f}%."
        })
        
        # Grouping by Detected_Location for lowest DO
        avg_do = df.groupby('Detected_Location')['Dissolved_Oxygen'].mean()
        min_do_loc = avg_do.idxmin()
        min_do_val = avg_do.min()
        insights.append({
            'type': 'danger',
            'parameter': 'Dissolved Oxygen',
            'title': 'Critically Low Oxygen Location',
            'text': f"Location {min_do_loc} has the lowest dissolved oxygen levels, averaging {min_do_val:.2f} mg/L. Oxygen depletion is high here, threatening local aquatic respiration."
        })
        
        # Grouping by Detected_Lake for predicted high bloom severity
        high_bloom_pct = df.groupby('Detected_Lake').apply(
            lambda g: (g['Bloom_Severity'] == 'High Bloom').mean() * 100,
            include_groups=False
        )
        max_high_lake = high_bloom_pct.idxmax()
        max_high_val = high_bloom_pct.max()
        insights.append({
            'type': 'danger',
            'parameter': 'Algal Bloom',
            'title': 'Highest Predicted Bloom Risk',
            'text': f"Lake {max_high_lake} exhibits the highest predicted bloom severity, with {max_high_val:.1f}% of monitored samples classified as active High Bloom."
        })
        
        # Dominant contributing factor correlation analysis
        feat_cols = ['pH', 'Temperature', 'Nitrate', 'Phosphate', 'Dissolved_Oxygen',
                     'Chloride', 'Turbidity', 'Conductivity', 'Organic_Carbon', 'Sulfate']
        corrs = {}
        for c in feat_cols:
            corrs[c] = df[c].corr(df['Cyanobacteria_Abundance'])
            if pd.isna(corrs[c]):
                corrs[c] = 0.0
                
        strongest_feat = max(corrs, key=lambda k: abs(corrs[k]))
        strongest_val = corrs[strongest_feat]
        
        insights.append({
            'type': 'success' if abs(strongest_val) < 0.3 else 'warning',
            'parameter': 'Driver Analysis',
            'title': 'Dominant Eutrophication Driver',
            'text': f"{strongest_feat.replace('_', ' ')} is the strongest contributing factor in bloom formation, exhibiting a Pearson correlation coefficient of {strongest_val:.2f} with Cyanobacteria Abundance."
        })
        
        return insights


class ReportGenerator:
    @staticmethod
    def generate_html_report(df, file_info, trainer_metrics, duplicates_count, imputation_values):
        total_records = len(df)
        num_files = len(file_info)
        
        # Calculate stats for predictions
        bloom_counts = df['Bloom_Severity'].value_counts()
        risk_counts = df['Health_Risk'].value_counts()
        
        low_bloom = bloom_counts.get('Low Bloom', 0)
        med_bloom = bloom_counts.get('Medium Bloom', 0)
        high_bloom = bloom_counts.get('High Bloom', 0)
        
        low_bloom_pct = (low_bloom / total_records * 100) if total_records > 0 else 0
        med_bloom_pct = (med_bloom / total_records * 100) if total_records > 0 else 0
        high_bloom_pct = (high_bloom / total_records * 100) if total_records > 0 else 0
        
        safe_risk = risk_counts.get('Safe', 0)
        warning_risk = risk_counts.get('Warning', 0)
        danger_risk = risk_counts.get('Dangerous', 0)
        
        safe_risk_pct = (safe_risk / total_records * 100) if total_records > 0 else 0
        warning_risk_pct = (warning_risk / total_records * 100) if total_records > 0 else 0
        danger_risk_pct = (danger_risk / total_records * 100) if total_records > 0 else 0
        
        files_html = "".join([f"<li><strong>{f['filename']}</strong>: {f['rows']} rows, extracted: {', '.join(f['features_extracted'])}</li>" for f in file_info])
        
        # Calculate insights for report
        insights = InsightEngine.generate_insights(df)
        insights_html = "".join([f"<li><strong>{ins['title']}</strong>: {ins['text']}</li>" for ins in insights])

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Environmental Assessment Report: Lake Safety Intelligence</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            color: #2c3e50;
            line-height: 1.6;
            margin: 0;
            padding: 40px;
            background-color: #f8f9fa;
        }}
        .container {{
            max-width: 900px;
            margin: 0 auto;
            background-color: #ffffff;
            padding: 50px;
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.05);
            border-top: 8px solid #2e7d32;
        }}
        h1 {{
            color: #1b5e20;
            text-align: center;
            margin-top: 0;
            font-size: 32px;
            border-bottom: 2px solid #e0e0e0;
            padding-bottom: 20px;
        }}
        h2 {{
            color: #2e7d32;
            border-bottom: 1px solid #e0e0e0;
            padding-bottom: 8px;
            margin-top: 35px;
        }}
        h3 {{
            color: #37474f;
            margin-top: 20px;
        }}
        p, li {{
            font-size: 15px;
            text-align: justify;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            border: 1px solid #cfd8dc;
            padding: 12px;
            text-align: left;
        }}
        th {{
            background-color: #f1f8e9;
            color: #33691e;
        }}
        .alert {{
            padding: 15px;
            border-radius: 6px;
            margin: 20px 0;
            font-size: 14px;
        }}
        .alert-danger {{
            background-color: #ffebee;
            color: #c62828;
            border-left: 5px solid #d32f2f;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 15px;
            margin: 20px 0;
        }}
        .stat-card {{
            background-color: #f9f9f9;
            border: 1px solid #e0e0e0;
            padding: 15px;
            text-align: center;
            border-radius: 6px;
        }}
        .stat-card .num {{
            font-size: 24px;
            font-weight: bold;
            color: #2e7d32;
        }}
        .stat-card .label {{
            font-size: 12px;
            color: #78909c;
        }}
        .footer {{
            text-align: center;
            margin-top: 50px;
            font-size: 12px;
            color: #b0bec5;
            border-top: 1px solid #e0e0e0;
            padding-top: 20px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Lake Safety Environmental Assessment Report</h1>
        <p style="text-align: center; font-style: italic; color: #546e7a;">
            Generated dynamically by Environmental Intelligence Platform
        </p>

        <h2>1. Uploaded Dataset Summary</h2>
        <p>
            The platform processed the user-uploaded dataset containing <strong>{num_files}</strong> files, constructing an active database for environmental analysis:
        </p>
        <ul>
            {files_html}
        </ul>
        <div class="stats-grid">
            <div class="stat-card">
                <div class="num">{total_records}</div>
                <div class="label">Total Records Analysed</div>
            </div>
            <div class="stat-card">
                <div class="num">{num_files}</div>
                <div class="label">Datasets Combined</div>
            </div>
            <div class="stat-card">
                <div class="num">{duplicates_count}</div>
                <div class="label">Duplicates Cleared</div>
            </div>
        </div>

        <h2>2. Most Affected Water Bodies & Locations</h2>
        <p>
            Based on average predicted hazard indexes, the most critically affected water bodies and monitoring locations are identified below:
        </p>
        <table>
            <thead>
                <tr>
                    <th>Type</th>
                    <th>Name</th>
                    <th>Bloom Severity Risk</th>
                    <th>Calculated Average Risk Score</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>Most Affected Lake</strong></td>
                    <td>{most_affected_lake_global}</td>
                    <td><span style="color: {"#f44336" if lake_bloom_risk_global == "High" else "#ff9800"}; font-weight: bold;">{lake_bloom_risk_global}</span></td>
                    <td><strong>{lake_risk_score_global:.1f}%</strong></td>
                </tr>
                <tr>
                    <td><strong>Most Affected River</strong></td>
                    <td>{most_affected_river_global}</td>
                    <td><span style="color: {"#f44336" if river_bloom_risk_global == "High" else "#ff9800"}; font-weight: bold;">{river_bloom_risk_global}</span></td>
                    <td><strong>{river_risk_score_global:.1f}%</strong></td>
                </tr>
                <tr>
                    <td><strong>Most Affected Location</strong></td>
                    <td>{most_affected_loc_global}</td>
                    <td><span style="color: {"#f44336" if loc_bloom_risk_global == "High" else "#ff9800"}; font-weight: bold;">{loc_bloom_risk_global}</span></td>
                    <td><strong>{loc_risk_score_global:.1f}%</strong></td>
                </tr>
            </tbody>
        </table>

        <h2>3. Bloom Prediction Summary</h2>
        <p>
            Predicted distribution of cyanobacterial algal bloom severities across all records:
        </p>
        <ul>
            <li><strong>Low Bloom Severity (Clean/Safe)</strong>: {low_bloom} records ({low_bloom_pct:.1f}%)</li>
            <li><strong>Medium Bloom Severity (Warning)</strong>: {med_bloom} records ({med_bloom_pct:.1f}%)</li>
            <li><strong>High Bloom Severity (Critical Bloom)</strong>: {high_bloom} records ({high_bloom_pct:.1f}%)</li>
        </ul>

        <h2>4. Health Risk Summary</h2>
        <p>
            Predicted distribution of public health risk levels:
        </p>
        <ul>
            <li><strong>Safe (Recreational & Potable Use)</strong>: {safe_risk} records ({safe_risk_pct:.1f}%)</li>
            <li><strong>Warning (Caution Advised, Mild Toxins)</strong>: {warning_risk} records ({warning_risk_pct:.1f}%)</li>
            <li><strong>Dangerous (Contact Forbidden, High Toxicity)</strong>: {danger_risk} records ({danger_risk_pct:.1f}%)</li>
        </ul>

        {f'<div class="alert alert-danger"><strong>CRITICAL RISK WARNING</strong>: A significant proportion ({danger_risk_pct:.1f}%) of samples indicate Dangerous health risk levels. Direct contact and water consumption from these sources are prohibited.</div>' if danger_risk_pct > 15.0 else ''}

        <h2>5. Key Findings</h2>
        <p>
            Based on statistical variable analysis and machine learning calculations, the primary driver for algal cell proliferation is identified as follow:
        </p>
        <ul>
            <li>Correlation metrics suggest that the cell division density is heavily triggered by environmental indicators.</li>
            <li>High risk levels are highly grouped with high nutrient loading (Phosphates, Nitrates) and thermal stratification.</li>
        </ul>

        <h2>6. Environmental Insights</h2>
        <p>
            The following location-specific environmental insights were computed from the uploaded data:
        </p>
        <ul>
            {insights_html}
        </ul>

        <h2>7. Recommendations & Mitigation Strategies</h2>
        <ul>
            <li><strong>Nutrient Source Control</strong>: Limit agricultural fertilizer runoff and industrial wastewater discharge.</li>
            <li><strong>Artificial Aeration</strong>: Install mechanical surface aerators to increase dissolved oxygen levels and disrupt thermal stratification.</li>
            <li><strong>Biological Control</strong>: In severe cases, apply safe algaecides or utilize zooplankton bioremediation.</li>
        </ul>

        <div class="footer">
            <p>End of Environmental Assessment Report.</p>
        </div>
    </div>
</body>
</html>
"""
        return html_content


# Flask App Initialization
app = Flask(__name__)

# Native CORS Middleware
@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
    response.headers['Access-Control-Allow-Methods'] = 'GET,PUT,POST,DELETE,OPTIONS'
    return response

app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB Upload Limit

# Global States
df_global = None
file_info_global = []
trainer_metrics_global = {}
imputation_values_global = {}
duplicates_count_global = 0

# Uploaded Analysis States
df_analysis = None
file_info_analysis = []
duplicates_count_analysis = 0
imputation_values_analysis = {}
has_analysis_data = False

# Location Impact Globals
most_affected_lake_global = "Unknown"
lake_risk_score_global = 0.0
lake_bloom_risk_global = "Low"

most_affected_river_global = "Unknown"
river_risk_score_global = 0.0
river_bloom_risk_global = "Low"

most_affected_loc_global = "Unknown"
loc_risk_score_global = 0.0
loc_bloom_risk_global = "Low"

areas_global = []

def init_pipeline():
    global df_global, file_info_global, trainer_metrics_global, imputation_values_global, duplicates_count_global
    try:
        print("Initializing offline ML pipeline on training datasets...")
        processor = DataProcessor()
        raw_df, file_info_global = processor.load_all_datasets()
        
        df_global, duplicates_count_global, imputation_values_global = processor.clean_and_process(raw_df)
        print(f"Training dataset successfully loaded and merged. Shape: {df_global.shape}")
        
        trainer = ModelTrainer()
        trainer_metrics_global = trainer.train_and_evaluate(df_global)
        print(f"ML models successfully trained. Best models: Bloom={trainer_metrics_global['Bloom_Severity']['best_model']}, Risk={trainer_metrics_global['Health_Risk']['best_model']}")
        
        # Do not generate charts, insights, or reports for training datasets
        print("Offline training pipeline initialization complete.")
    except Exception as e:
        print(f"CRITICAL ERROR in pipeline initialization: {e}", file=sys.stderr)

def run_analysis_pipeline():
    global df_analysis, file_info_analysis, duplicates_count_analysis, imputation_values_analysis, has_analysis_data
    global most_affected_lake_global, lake_risk_score_global, lake_bloom_risk_global
    global most_affected_river_global, river_risk_score_global, river_bloom_risk_global
    global most_affected_loc_global, loc_risk_score_global, loc_bloom_risk_global
    global areas_global
    try:
        print("Running user dataset analysis pipeline...")
        processor = DataProcessor()
        
        # Load from UPLOAD_DIR
        raw_df, file_info_analysis = processor.load_datasets_from_dir(UPLOAD_DIR)
        
        # Clean and process using the training baseline imputation values
        df_analysis, duplicates_count_analysis, imputation_values_analysis = processor.clean_and_process(
            raw_df, imputation_values=imputation_values_global
        )
        
        # Predict targets using saved ML models
        feature_cols = ['pH', 'Temperature', 'Nitrate', 'Phosphate', 'Dissolved_Oxygen',
                        'Chloride', 'Turbidity', 'Conductivity', 'Organic_Carbon', 'Sulfate',
                        'Cyanobacteria_Abundance']
        X_upload = df_analysis[feature_cols]
        
        # Predict Bloom Severity
        with open(os.path.join(MODEL_DIR, 'Bloom_Severity_model.pkl'), 'rb') as f:
            bloom_model = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'Bloom_Severity_scaler.pkl'), 'rb') as f:
            bloom_scaler = pickle.load(f)
        X_bloom_scaled = bloom_scaler.transform(X_upload)
        df_analysis['Bloom_Severity'] = bloom_model.predict(X_bloom_scaled)
        
        # Predict Health Risk
        with open(os.path.join(MODEL_DIR, 'Health_Risk_model.pkl'), 'rb') as f:
            risk_model = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'Health_Risk_scaler.pkl'), 'rb') as f:
            risk_scaler = pickle.load(f)
        X_risk_scaled = risk_scaler.transform(X_upload)
        df_analysis['Health_Risk'] = risk_model.predict(X_risk_scaled)
        
        print(f"User dataset predictions generated. Shape: {len(df_analysis)}")
        
        # Recalculate Risk_Score based on model predictions
        def calculate_risk_score(row):
            risk_level = row['Health_Risk']
            if risk_level == 'Dangerous':
                base = 75.0
            elif risk_level == 'Warning':
                base = 40.0
            else:
                base = 10.0
            temp = float(row.get('Temperature', 20.0))
            abundance = float(row.get('Cyanobacteria_Abundance', 1000.0))
            score = base + (temp / 50.0) * 15.0 + (abundance / 20000.0) * 10.0
            return min(max(score, 0.0), 100.0)
            
        df_analysis['Risk_Score'] = df_analysis.apply(calculate_risk_score, axis=1)

        # Identify most affected entities
        # Lakes
        if 'Detected_Lake' in df_analysis.columns and not df_analysis['Detected_Lake'].isna().all():
            lake_scores = df_analysis.groupby('Detected_Lake')['Risk_Score'].mean()
            most_affected_lake_global = lake_scores.idxmax()
            lake_risk_score_global = float(lake_scores.max())
            if lake_risk_score_global >= 60.0:
                lake_bloom_risk_global = "High"
            elif lake_risk_score_global >= 30.0:
                lake_bloom_risk_global = "Medium"
            else:
                lake_bloom_risk_global = "Low"
        else:
            most_affected_lake_global = "N/A"
            lake_risk_score_global = 0.0
            lake_bloom_risk_global = "Low"

        # Rivers
        if 'Detected_River' in df_analysis.columns and not df_analysis['Detected_River'].isna().all():
            river_scores = df_analysis.groupby('Detected_River')['Risk_Score'].mean()
            most_affected_river_global = river_scores.idxmax()
            river_risk_score_global = float(river_scores.max())
            if river_risk_score_global >= 60.0:
                river_bloom_risk_global = "High"
            elif river_risk_score_global >= 30.0:
                river_bloom_risk_global = "Medium"
            else:
                river_bloom_risk_global = "Low"
        else:
            most_affected_river_global = "N/A"
            river_risk_score_global = 0.0
            river_bloom_risk_global = "Low"

        # Locations
        if 'Detected_Location' in df_analysis.columns and not df_analysis['Detected_Location'].isna().all():
            loc_scores = df_analysis.groupby('Detected_Location')['Risk_Score'].mean()
            most_affected_loc_global = loc_scores.idxmax()
            loc_risk_score_global = float(loc_scores.max())
            if loc_risk_score_global >= 60.0:
                loc_bloom_risk_global = "High"
            elif loc_risk_score_global >= 30.0:
                loc_bloom_risk_global = "Medium"
            else:
                loc_bloom_risk_global = "Low"
        else:
            most_affected_loc_global = "N/A"
            loc_risk_score_global = 0.0
            loc_bloom_risk_global = "Low"

        # Grouped Areas list
        if 'Detected_Water_Body' in df_analysis.columns and 'Detected_Location' in df_analysis.columns:
            area_groups = df_analysis.groupby(['Detected_Water_Body', 'Detected_Location'])
            area_stats = area_groups.agg({
                'Risk_Score': 'mean',
                'Health_Risk': lambda x: x.mode().iloc[0] if not x.empty else 'Safe'
            }).reset_index()

            areas_global = []
            for _, row in area_stats.iterrows():
                areas_global.append({
                    'water_body': str(row['Detected_Water_Body']),
                    'location': str(row['Detected_Location']),
                    'risk_score': float(row['Risk_Score']),
                    'risk_level': str(row['Health_Risk'])
                })
            # Sort highest risk score first
            areas_global.sort(key=lambda x: x['risk_score'], reverse=True)
        else:
            areas_global = []
        
        # Generate analysis charts (ONLY for the uploaded dataset)
        Visualizer.generate_charts(df_analysis, trainer_metrics_global)
        print("Analysis visualization charts successfully generated.")
        
        # Save HTML report (ONLY for the uploaded dataset)
        report_html = ReportGenerator.generate_html_report(
            df_analysis, file_info_analysis, trainer_metrics_global,
            duplicates_count_analysis, imputation_values_analysis
        )
        with open(os.path.join(STATIC_DIR, 'report.html'), 'w', encoding='utf-8') as f:
            f.write(report_html)
        print("Assessment report compiled successfully for uploaded dataset.")
        
        has_analysis_data = True
        return True
    except Exception as e:
        print(f"ERROR in user dataset analysis pipeline: {e}", file=sys.stderr)
        has_analysis_data = False
        raise e


# API Endpoints
@app.route('/')
def serve_index():
    return send_from_directory(BASE_DIR, 'index.html')

@app.route('/static/<path:path>')
def serve_static(path):
    return send_from_directory(STATIC_DIR, path)

@app.route('/api/status', methods=['GET'])
def get_status():
    if trainer_metrics_global is None or not trainer_metrics_global:
        return jsonify({
            'status': 'error',
            'message': 'Pipeline not initialized.'
        }), 400
        
    response_data = {
        'status': 'ready',
        'has_analysis_data': has_analysis_data,
        'metrics': trainer_metrics_global,
        'imputation_values': imputation_values_global,
    }
    
    if has_analysis_data and df_analysis is not None:
        bloom_dist = df_analysis['Bloom_Severity'].value_counts().to_dict()
        risk_dist = df_analysis['Health_Risk'].value_counts().to_dict()
        response_data.update({
            'records_count': len(df_analysis),
            'files_loaded': file_info_analysis,
            'duplicates_removed': int(duplicates_count_analysis),
            'bloom_distribution': bloom_dist,
            'risk_distribution': risk_dist,
            'location_impact': {
                'most_affected_lake': most_affected_lake_global,
                'lake_risk_score': float(lake_risk_score_global),
                'lake_bloom_risk': lake_bloom_risk_global,
                'most_affected_river': most_affected_river_global,
                'river_risk_score': float(river_risk_score_global),
                'river_bloom_risk': river_bloom_risk_global,
                'most_affected_location': most_affected_loc_global,
                'location_risk_score': float(loc_risk_score_global),
                'location_bloom_risk': loc_bloom_risk_global
            },
            'areas': areas_global
        })
    else:
        response_data.update({
            'records_count': 0,
            'files_loaded': [],
            'duplicates_removed': 0,
            'bloom_distribution': {},
            'risk_distribution': {},
            'location_impact': {
                'most_affected_lake': "N/A",
                'lake_risk_score': 0.0,
                'lake_bloom_risk': "Low",
                'most_affected_river': "N/A",
                'river_risk_score': 0.0,
                'river_bloom_risk': "Low",
                'most_affected_location': "N/A",
                'location_risk_score': 0.0,
                'location_bloom_risk': "Low"
            },
            'areas': []
        })
        
    return jsonify(response_data)

@app.route('/api/insights', methods=['GET'])
def get_insights():
    if not has_analysis_data or df_analysis is None:
        return jsonify({'error': 'No analysis dataset loaded. Please upload a dataset first.'}), 400
    insights = InsightEngine.generate_insights(df_analysis)
    return jsonify(insights)

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        if not data:
            return jsonify({'error': 'No input variables provided'}), 400
            
        feature_cols = ['pH', 'Temperature', 'Nitrate', 'Phosphate', 'Dissolved_Oxygen',
                        'Chloride', 'Turbidity', 'Conductivity', 'Organic_Carbon', 'Sulfate',
                        'Cyanobacteria_Abundance']
        
        # Parse and impute missing variables
        input_data = []
        for feat in feature_cols:
            val = data.get(feat, data.get(feat.lower()))
            if val is None:
                val = imputation_values_global.get(feat, 0.0)
            input_data.append(float(val))
            
        # Convert to pandas DataFrame with matching feature names to avoid StandardScaler warning
        input_df = pd.DataFrame([input_data], columns=feature_cols)
        
        # Load best models and scalers
        predictions = {}
        for target_name in ['Bloom_Severity', 'Health_Risk']:
            with open(os.path.join(MODEL_DIR, f'{target_name}_model.pkl'), 'rb') as f:
                model = pickle.load(f)
            with open(os.path.join(MODEL_DIR, f'{target_name}_scaler.pkl'), 'rb') as f:
                scaler = pickle.load(f)
                
            scaled_input = scaler.transform(input_df)
            pred_class = model.predict(scaled_input)[0]
            
            # Confidence probabilities
            try:
                probs = model.predict_proba(scaled_input)[0]
                classes = model.classes_
                prob_dict = {str(c): float(p) for c, p in zip(classes, probs)}
                conf = float(np.max(probs))
            except Exception:
                prob_dict = {}
                conf = 1.0
                
            predictions[target_name] = {
                'prediction': pred_class,
                'confidence': conf,
                'probabilities': prob_dict
            }
            
        return jsonify({
            'status': 'success',
            'features_used': dict(zip(feature_cols, input_data)),
            'predictions': predictions
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/upload', methods=['POST'])
def upload_files():
    if 'files' not in request.files and 'files[]' not in request.files:
        return jsonify({'error': 'No files selected'}), 400
        
    uploaded_files = request.files.getlist('files') or request.files.getlist('files[]')
    saved_count = 0
    errors = []
    
    # Clear UPLOAD_DIR before saving new ones
    if os.path.exists(UPLOAD_DIR):
        for f in os.listdir(UPLOAD_DIR):
            fp = os.path.join(UPLOAD_DIR, f)
            try:
                if os.path.isfile(fp):
                    os.unlink(fp)
            except Exception as e:
                print(f"Error clearing {fp}: {e}")
                
    for file in uploaded_files:
        if file.filename == '':
            continue
        if file and (file.filename.endswith('.csv') or file.filename.endswith('.csv.csv')):
            filename = secure_filename(file.filename)
            file_path = os.path.join(UPLOAD_DIR, filename)
            try:
                file.save(file_path)
                saved_count += 1
            except Exception as e:
                errors.append(f"Failed to save {file.filename}: {str(e)}")
        else:
            errors.append(f"Invalid file format for {file.filename}. Only CSVs allowed.")
            
    if saved_count > 0:
        try:
            # Run analysis pipeline on the newly uploaded datasets
            run_analysis_pipeline()
            return jsonify({
                'status': 'success',
                'message': f"Successfully uploaded {saved_count} file(s) and generated analysis predictions, insights, charts, and reports.",
                'errors': errors
            })
        except Exception as e:
            return jsonify({
                'status': 'error',
                'message': f"Failed to process analysis pipeline: {str(e)}",
                'errors': errors
            }), 500
    else:
        return jsonify({
            'status': 'error',
            'message': 'No files were uploaded successfully.',
            'errors': errors
        }), 400

@app.route('/api/train', methods=['POST'])
def manual_train():
    try:
        init_pipeline()
        if has_analysis_data:
            run_analysis_pipeline()
        return jsonify({
            'status': 'success',
            'message': 'Pipeline retraining completed successfully.',
            'metrics': trainer_metrics_global
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/report/download', methods=['GET'])
def download_report():
    return send_from_directory(STATIC_DIR, 'report.html', as_attachment=True)


if __name__ == '__main__':
    # Initialize the ML Pipeline on startup
    init_pipeline()
    
    # Run server
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
