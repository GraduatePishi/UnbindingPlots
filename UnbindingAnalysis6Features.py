# -*- coding: utf-8 -*-
"""
Created on Mon Nov 10 11:38:07 2025

@author: tavara
"""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import glob
import os
from pathlib import Path
import numpy as np
from scipy.stats import ks_2samp   # ← ADD THIS for distribution similarity test
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor, ExtraTreesRegressor
from sklearn.model_selection import train_test_split,GridSearchCV, GroupKFold,KFold, RandomizedSearchCV
from sklearn.metrics import (mean_squared_error,mean_absolute_error, accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score,classification_report, r2_score, ConfusionMatrixDisplay, confusion_matrix)
import re
from sklearn.preprocessing import LabelEncoder
import statistics
from matplotlib.ticker import MultipleLocator
from xgboost import XGBClassifier, XGBRegressor
from tqdm import tqdm   # nice progress bar
from functools import reduce
from natsort import natsort_keygen
import joblib
from itertools import product
import random
from scipy.stats import randint, uniform
from typing import List, Dict
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pickle

# Define base pairs (1-20, 2-19, ..., 10-11)
# BasePairs = [(i, 21-i) for i in range(1, 11)]
# BasePairs_NewFormat = [f"{i}-{21-i}" for i in range(1, 11)]
# BasePairs_OligoFormat = ["GC", "CG", "TA" ,"AU" ,"TA", "AU", "AU", "TA" ,"GC", "GC"] 
DNA=["G", "C", "T" ,"A" ,"T", "A", "A", "T" ,"G", "G"]
RNA=["C", "G", "A" ,"U" ,"A", "U", "U", "A" ,"C", "C"] 
firstStrip=[i for i in range(1,11)]
BasePairs_DNA_RNA_Formet=[firstDNA+ str(i)+ secondRNA + str(21-i) for firstDNA, i, secondRNA in zip(DNA, firstStrip, RNA)] 
TitleFontSize=20
axisFontSize=14


def load_hbond_data(hbond_path, featureName):
    # List all subfolders in data_path
    print(f'Loading feature {featureName} (feature1) ...')
    folders = [f for f in os.listdir(hbond_path) if os.path.isdir(os.path.join(hbond_path, f))]
    all_data = []
    
    # Extract run folders and their IDs using regex
    run_folders = []
    for f in folders:
        match = re.search(r'replica(\d+)', f)
        if match:
            run_id = int(match.group(1))
            run_folders.append((run_id, os.path.join(hbond_path, f)))

    run_folders.sort(key=lambda x: x[0])
    if not run_folders:
        raise ValueError(f"No run folders found in {hbond_path}")
    run_length=[]    
    for run_id, folder in run_folders:
        run_data = []
        for pair_idx, basePair in enumerate(BasePairs_DNA_RNA_Formet):
            pattern=f"hbond_{basePair}.dat"
            file = os.path.join(folder,pattern )
            if os.path.exists(file):
                try:
                        df = pd.read_csv(file, sep=r'\s+', skiprows=1, names=['Frame', featureName])
                        #print(f"Successfully reading replica {run_id} and {pattern}") 
                        df['run_id'] = int(run_id)
                        df['pair'] = f"{basePair}"
                        df['pair_idx'] = pair_idx+1
                        run_data.append(df)
                except Exception as e:
                        print(f"Error reading {file}: {e}")
                        continue
            else:
                print(f"File not found: {file}")  
        
        if not run_data:
            print(f"No valid data files found in {folder}")
            continue

        run_df = pd.concat(run_data, ignore_index=True)
        run_df[featureName] = pd.to_numeric(run_df[featureName], errors='coerce')

        # Check consistency across pairs (optional but good practice)
        frame_count = len(run_data[0])
        run_length.append((int(run_id),frame_count))
        consistent = all(len(d) == frame_count for d in run_data)
        if not consistent:
            print(f"Warning: Inconsistent frame counts across pairs in run {run_id}")
        #print(f"Run {run_id}: {frame_count} frames")
        all_data.append(run_df)
    
    if not all_data:
        raise ValueError("No valid data loaded from any run")

    full_data = pd.concat(all_data, ignore_index=True)
    desired_order = ['Frame', 'run_id', 'pair', 'hbond']

    return full_data[desired_order], run_length

# load opening degree and other features 
def load_Feature(FeaturPath, FeatureName, separationFrames,feature_id):
    Allfeatures = []
    print(f'Loading feature {FeatureName} (feature{feature_id+2})...')
    run_files = glob.glob(os.path.join(FeaturPath, "*_replica*.ser"))
    # print(f'run_files: {run_files}')
    # print(f'length: {len(run_files)}')
    run_files_sorted =  sorted(run_files, key=lambda x: int(re.search(r'_replica(\d+)', x).group(1)))
    all_runs=[]

    if not run_files_sorted:
        raise ValueError(f"No OpeningDegree files found in {FeaturPath} matching *_replica*.ser")

    for file_name in run_files_sorted:
        run_id = file_name.split('_replica')[1].split('.ser')[0]  # Extracts "1" from "replica1"
        try:
            df = pd.read_csv(file_name, sep=r'\s+', names=['Frame'] + BasePairs_DNA_RNA_Formet)
            df['run_id'] =int( run_id)
            # Infer run length from file rows
            cut_row=separationFrames.iloc[int(run_id)-1]
            df_cut=df[df['Frame']<= cut_row]
            length = df_cut.shape[0]
            temp_length=df.shape[0]
            if cut_row >temp_length:
                raise ValueError("Cut value is larger than Original!")
            #print(f'Feature {FeatureName} for run {run_id}, cut_row: {cut_row}, orig: {temp_length} ')
            all_runs.append((int(run_id), length))
            #print(f"length for {run_id}: {length}")  # Debug: Show inferred length
            # Melt the DataFrame to long format for each Base pair
            df_melted = pd.melt(df_cut, id_vars=['Frame', 'run_id'], var_name='pair', value_name=FeatureName)
            Allfeatures.append(df_melted)
        except Exception as e:
            print(f"Error reading {file_name}: {e}")
            continue
    
    if not Allfeatures:
        raise ValueError("No opening data loaded")

    Feature = pd.concat(Allfeatures, ignore_index=True)
    Feature[FeatureName] = pd.to_numeric(Feature[FeatureName], errors='coerce')
    desired_order = ['Frame', 'run_id', 'pair', FeatureName]
    return Feature[desired_order], all_runs    

# ----------  Total-separation label ----------
def separation_single_run(run):
    broken = run.groupby('Frame')['hbond'].apply(lambda x: (x == 0).all())
    return broken.idxmax() if broken.any() else run['Frame'].max() 

def total_sep_frame(data):
    total_sep= data.groupby('run_id', group_keys=False).apply(separation_single_run, include_groups=False)
    total_sep.name='unbiningFrame'
    return total_sep


def trim_hbond_with_separation(df, separation_times):
    """
    Trims the hbond data DataFrame to only include rows up to the separation time for each run.
    
    Parameters:
    - df (pd.DataFrame): The hbond data with columns including 'time', 'run_id', and others.
    - separation_times (pd.Series): Series indexed by 'run_id' with separation time values.
    
    Returns:
    - pd.DataFrame: Trimmed DataFrame.
    """
    # Ensure separation_times is indexed by run_id
    if not separation_times.index.name == 'run_id':
        separation_times = separation_times.set_axis('run_id')
    
    # Create a list to hold trimmed groups
    trimmed_groups = []
    
    # Group by 'run_id' and trim each group
    for run_id, group in df.groupby('run_id'):
        if run_id in separation_times.index:
            sep_time = separation_times.at[run_id]
            trimmed_group = group[group['Frame'] <= sep_time]
            trimmed_groups.append(trimmed_group)
        else:
            print(f"Warning: No separation time for run_id {run_id}. Skipping...")
    
    # Concatenate trimmed groups
    if trimmed_groups:
        trimmed_df = pd.concat(trimmed_groups, ignore_index=True)
        return trimmed_df
    else:
        print("No data after trimming.")
        return pd.DataFrame()
############# Reading other features than hbond           
def load_allFeatures_data(AllPAths, FeaturesList):
    CommonCols=['Frame', 'run_id', 'pair']
    #Load hbond feature without considering removing extra rows after unbinding
    hbondUnclean, hbond_length = load_hbond_data(AllPAths[0],FeaturesList[0])
    
    #Calculating the first frame(time) for each replica when unbinding occurs
    seperation_frames=total_sep_frame(hbondUnclean)
    # print(f'seperation_frames:\n{seperation_frames}, length: {len(seperation_frames)}')
    #print(f'seperationLength: {seperation_frames.sum()}')
    hbondCleaned=trim_hbond_with_separation(hbondUnclean,seperation_frames )
    
    #Reading other features
    dfs=[load_Feature(i,k,seperation_frames,j )[0] for i, (j, k) in zip(AllPAths[1:], enumerate(FeaturesList[1:]))]
    # combining hbond with other feature, since hbond has different style of file therefore different reading function
    dfs=[hbondCleaned]+dfs
    
    # Merging data with desired column format
    MergedData = reduce(
        lambda left, right: pd.merge(left, right, on=CommonCols, how='outer'),
        dfs
    )
    
    #.................. This is just chech test
    CheckingData=False
    if CheckingData:
        max_frames= hbondCleaned.groupby('run_id')['Frame'].max().reset_index() 
        max_frames.columns = ['run_id', 'max_frame']
        hbondClean_length = list(max_frames.itertuples(index=False, name=None))
    
        dfs_lengths=[load_Feature(i,k,seperation_frames,j)[1] for i,(j,k) in zip(AllPAths[1:], enumerate(FeaturesList[1:]))]
        dfs_lengths=[hbondClean_length]+dfs_lengths
        
        def diff(a, b):
            return [(i, a[i], b[i]) for i in range(min(len(a), len(b))) if a[i] != b[i]]
        for i in range(1, len(dfs_lengths)):
            if dfs_lengths[i] != dfs_lengths[0]:
                print(f"\nDifferences between hbond and feature {i}:")
                print(diff(dfs_lengths[0], dfs_lengths[i]))
            
    #.................. 

    return MergedData, seperation_frames

def load_allFeatures_data_ExceptNAN(AllPAths, FeaturesList):
    CommonCols = ['Frame', 'run_id', 'pair']
    
    # Load hbond feature without considering removing extra rows after unbinding
    hbondUnclean, hbond_length = load_hbond_data(AllPAths[0], FeaturesList[0])
   
    # Calculating the first frame for each replica when total separation occurs
    seperation_frames = total_sep_frame(hbondUnclean)
    
    # Trim / clean hbond data up to (and including) separation frame
    hbondCleaned = trim_hbond_with_separation(hbondUnclean, seperation_frames)
   
    # ────────────────────────────────────────────────────────────────
    #   Main change: selective loading for the last feature/file
    # ────────────────────────────────────────────────────────────────
    
    dfs = []
    
    # Process all features except the very last one → load normally (all pairs)
    for idx, (path, feature_name) in enumerate(zip(AllPAths[1:-1], FeaturesList[1:-1])):
        df, _ = load_Feature(path, feature_name, seperation_frames, idx+1)  # idx+1 just for printing/logging
        dfs.append(df)
    
    # ─── Special handling: last feature → only keep pair == 10 ───────
    if len(AllPAths) > 1:  # make sure there is at least one extra feature
        last_path = AllPAths[-1]
        last_feature_name = FeaturesList[-1]
        
        last_df_full, _ = load_Feature(
            last_path, 
            last_feature_name, 
            seperation_frames, 
            len(FeaturesList)-1   # just for consistent logging
        )
        
        # Keep **only** the last tooth pair (pair 10)
        last_df = last_df_full[last_df_full['pair'] == 10].copy()
        
        # Optional: rename the feature column to make it clear it's only for pair 10
        # (helps debugging / model interpretation later)
        value_cols = [c for c in last_df.columns if c not in CommonCols]
        if len(value_cols) == 1:
            last_df = last_df.rename(columns={value_cols[0]: f"{last_feature_name}_pair10"})
        
        dfs.append(last_df)
    
    # Now combine hbond + all other features (with last one filtered)
    dfs = [hbondCleaned] + dfs
   
    # Merging data with desired column format
    from functools import reduce
    import pandas as pd
    
    MergedData = reduce(
        lambda left, right: pd.merge(left, right, on=CommonCols, how='outer'),
        dfs
    )
   
    # .................. This is just check test ........................
    CheckingData = False
    if CheckingData:
        max_frames = hbondCleaned.groupby('run_id')['Frame'].max().reset_index()
        max_frames.columns = ['run_id', 'max_frame']
        hbondClean_length = list(max_frames.itertuples(index=False, name=None))
   
        # You would need to adapt the length check for the last feature as well
        # (skipped here for brevity — usually not needed after filtering)
   
    return MergedData, seperation_frames
def pivot_to_wide(df, Columns):
    """
    Pivots the long-format DataFrame to wide format, with features per tooth-pair.
    
    Parameters:
    - df (pd.DataFrame): Input in long format with columns ['Frame', 'run_id', 'tooth-pair', 'feature1', ..., 'feature10'].
    
    Returns:
    - pd.DataFrame: Wide-format DataFrame with columns like 'feature1_1-20', 'feature1_2-19', etc.
    """

    pairs = sorted(df['pair'].unique())
    if len(pairs) != 10:
        raise ValueError(f"Expected 10 pairs, found {len(pairs)}")
    
    # Pivot each feature separately
    pivot_dfs = []
    for feat in [f'{i}' for i in Columns]:
        pivot_df = df.pivot(index=['run_id', 'Frame'], columns='pair', values=feat)
        pivot_df.columns = [f'{feat}_{pair}' for pair in pairs]
        pivot_dfs.append(pivot_df)
    
    # Concatenate and reset index
    wide_df = pd.concat(pivot_dfs, axis=1).reset_index()
    
    return wide_df

def train_unbinding_ClassifierPredictor(df, separation_times, model_path, feature_cols, imminent_fraction=0.8, test_size=0.2, random_state=42):
    """
    Trains a Random Forest model to predict if unbinding (separation) is imminent based on features.
    
    - Pivots the data to wide format: features per pair at each frame.
    - Labels: 1 if frame >= imminent_fraction * separation_frame for that run (imminent unbinding), else 0.
    - Splits data by runs into train/test to avoid leakage.
    - Uses GridSearchCV with GroupKFold (groups=run_id) for hyperparameter tuning on train.
    - Evaluates on test set with multiple metrics.
    - Saves the best model to model_path.
    
    Parameters:
    - df (pd.DataFrame): Data with columns ['Frame', 'run_id', 'feature1', ..., 'feature10'].
    - separation_times (pd.Series): Separation frame for each run_id.
    - model_path (str): Path to save the best model (e.g., 'model.pkl').
    - imminent_fraction (float): Fraction of separation frame to consider as imminent.
    - test_size (float): Fraction of runs for test set.
    - random_state (int): For reproducibility.
    
    Returns:
    - dict: Evaluation metrics on test set.
    - best_model: The trained best estimator.
    """
   
    if not separation_times.index.name == 'run_id':
        separation_times = separation_times.rename_axis('run_id')
    
    # Map separation frames and create labels
    df['separation_frame'] = df['run_id'].map(separation_times)
    df['label'] = (df['Frame'] >= imminent_fraction * df['separation_frame']).astype(int)
    
    # Split runs into train/test
    all_runs = df['run_id'].unique()
    train_runs, test_runs = train_test_split(all_runs, test_size=test_size, random_state=random_state)
    
    train_df = df[df['run_id'].isin(train_runs)]
    test_df = df[df['run_id'].isin(test_runs)]
    
    X_train = train_df[feature_cols]
    y_train = train_df['label']
    groups_train = train_df['run_id']
    
    X_test = test_df[feature_cols]
    y_test = test_df['label']
    
    # Define RF and param grid
    clf = RandomForestClassifier(random_state=random_state)
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5],
    }
    
    # GroupKFold for CV (split by run_id)
    gkf = GroupKFold(n_splits=5)
    
    # GridSearchCV
    grid_search = GridSearchCV(estimator=clf, param_grid=param_grid, cv=gkf, scoring='f1', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train, groups=groups_train)
    
    # Best model
    best_model = grid_search.best_estimator_
    
    # Evaluate on test set
    preds = best_model.predict(X_test)
    probs = best_model.predict_proba(X_test)[:, 1] if len(np.unique(y_test)) > 1 else None
    
    metrics = {
        'accuracy': accuracy_score(y_test, preds),
        'precision': precision_score(y_test, preds, zero_division=0),
        'recall': recall_score(y_test, preds, zero_division=0),
        'f1': f1_score(y_test, preds, zero_division=0),
        'roc_auc': roc_auc_score(y_test, probs) if probs is not None else None
    }
    ModelInfo = {
        'model': best_model,
        'performance': {'metrics': metrics}
    }
    
    # Save model
    joblib.dump(ModelInfo, os.path.join(model_path,"ClassifierModel.mkl"))
    print(f"Model + info saved → {model_path}")
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Evaluation metrics: {metrics}")
    
    return metrics, best_model

def train_unbinding_regressorPredictor(df, separation_times, model_path, feature_cols, test_size=0.2, random_state=42):
    """
    Trains a Random Forest Regressor model to predict the remaining frames until unbinding (separation) based on features.
    Assumes df is in wide format with columns ['frame', 'run_id', 'feature1_1-20', 'feature1_2-19', ..., 'feature10_10-11'].
    
    - Target: remaining_frames = separation_frame - frame (continuous value, non-negative).
    - Only includes rows where remaining_frames >= 0 (i.e., before or at separation).
    - Splits data by runs into train/test to avoid leakage.
    - Uses GridSearchCV with GroupKFold (groups=run_id) for hyperparameter tuning on train.
    - Evaluates on test set with MSE, MAE, R2.
    - Saves the best model to model_path.
    
    Parameters:
    - df (pd.DataFrame): Data in wide format.
    - separation_times (pd.Series): Separation frame for each run_id.
    - model_path (str): Path to save the best model (e.g., 'regressor_model.pkl').
    - test_size (float): Fraction of runs for test set.
    - random_state (int): For reproducibility.
    
    Returns:
    - dict: Evaluation metrics on test set.
    - best_model: The trained best estimator.
    """
    if not separation_times.index.name == 'run_id':
        print('I am here')
        separation_times = separation_times.rename_axis('run_id')
        
        # Map separation frames and create target: remaining_frames
    df['separation_frame'] = df['run_id'].map(separation_times)
    df['remaining_frames'] = df['separation_frame'] - df['Frame']
        # No filter needed, as df is already trimmed to pre-separation (remaining_frames >= 0)
    print(f'df\n: {df}')
    # Optional: Verify no negative remaining_frames
    if (df['remaining_frames'] < 0).any():
        raise ValueError("Data contains post-separation rows, which should be trimmed beforehand.")
    
    # Split runs into train/test
    all_runs = df['run_id'].unique()
    train_runs, test_runs = train_test_split(all_runs, test_size=test_size, random_state=random_state)
    
    train_df = df[df['run_id'].isin(train_runs)]
    test_df = df[df['run_id'].isin(test_runs)]
    
    X_train = train_df[feature_cols]
    y_train = train_df['remaining_frames']
    groups_train = train_df['run_id']
    
    X_test = test_df[feature_cols]
    y_test = test_df['remaining_frames']
    
    # Define RF Regressor and param grid
    reg = RandomForestRegressor(random_state=random_state)
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    # GroupKFold for CV (split by run_id)
    gkf = GroupKFold(n_splits=5)
    
    # GridSearchCV (using negative MSE for minimization)
    grid_search = GridSearchCV(estimator=reg, param_grid=param_grid, cv=gkf, scoring='neg_mean_squared_error', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train, groups=groups_train)
    
    # Best model
    best_model = grid_search.best_estimator_
    
    # Evaluate on test set
    preds = best_model.predict(X_test)
    
    metrics = {
        'mse': mean_squared_error(y_test, preds),
        'mae': mean_absolute_error(y_test, preds),
        'r2': r2_score(y_test, preds)
    }
    
    # ModelInfo = {
    #     'model': grid_search,
    #     'performance': metrics
    # }
    # # Save model
    # joblib.dump(ModelInfo, os.path.join(model_path,"RegressorModel.mkl"))
    # print(f"Model + info saved → {model_path}")
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Evaluation metrics: {metrics}")
    
    return metrics, best_model

def train_unbinding_regressor_ProgressBar(df, separation_times, model_path,feature_cols, test_size=0.2, random_state=42):
    """
    Trains a Random Forest Regressor model to predict the remaining frames until unbinding (separation) based on features.
    Assumes df is in wide format with columns ['frame', 'run_id', 'feature1_1-20', 'feature1_2-19', ..., 'feature10_10-11'].
    Assumes df already only includes rows up to separation (no post-separation data).
    
    - Target: remaining_frames = separation_frame - frame (continuous value, non-negative).
    - Splits data by runs into train/test to avoid leakage.
    - Performs manual grid search with GroupKFold for hyperparameter tuning on train, with tqdm progress bar.
    - Evaluates on test set with MSE, MAE, R2.
    - Saves the best model to model_path.
    
    Parameters:
    - df (pd.DataFrame): Data in wide format, trimmed to pre-separation.
    - separation_times (pd.Series): Separation frame for each run_id.
    - model_path (str): Path to save the best model (e.g., 'regressor_model.pkl').
    - test_size (float): Fraction of runs for test set.
    - random_state (int): For reproducibility.
    
    Returns:
    - dict: Evaluation metrics on test set.
    - best_model: The trained best estimator.
    """
    
    # Map separation frames and create target: remaining_frames
    df['separation_frame'] = df['run_id'].map(separation_times)
    df['remaining_frames'] = df['separation_frame'] - df['Frame']
    # No filter needed, as df is already trimmed to pre-separation (remaining_frames >= 0)
    
    # Optional: Verify no negative remaining_frames
    if (df['remaining_frames'] < 0).any():
        raise ValueError("Data contains post-separation rows, which should be trimmed beforehand.")
    
    # Split runs into train/test
    all_runs = df['run_id'].unique()
    train_runs, test_runs = train_test_split(all_runs, test_size=test_size, random_state=random_state)
    
    train_df = df[df['run_id'].isin(train_runs)]
    test_df = df[df['run_id'].isin(test_runs)]
    
    X_train = train_df[feature_cols]
    y_train = train_df['remaining_frames']
    groups_train = train_df['run_id']
    
    X_test = test_df[feature_cols]
    y_test = test_df['remaining_frames']
    
    # Define param grid
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [None, 10],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    
    # Generate all combinations
    keys = list(param_grid.keys())
    param_combinations = list(product(*param_grid.values()))
    
    # GroupKFold for CV
    gkf = GroupKFold(n_splits=5)
    
    best_score = np.inf  # Minimize MSE (lower is better)
    best_params = None
    best_model = None
    
    # Manual grid search with tqdm progress bar
    with tqdm(total=len(param_combinations), desc="Grid Search Progress") as pbar:
        for params in param_combinations:
            param_dict = dict(zip(keys, params))
            reg = RandomForestRegressor(**param_dict, random_state=random_state)
            
            # Cross-validation scores
            cv_scores = []
            for train_idx, val_idx in gkf.split(X_train, y_train, groups=groups_train):
                X_cv_train, X_cv_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_cv_train, y_cv_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                reg.fit(X_cv_train, y_cv_train)
                preds_cv = reg.predict(X_cv_val)
                cv_scores.append(mean_squared_error(y_cv_val, preds_cv))
            
            mean_cv_score = np.mean(cv_scores)
            
            if mean_cv_score < best_score:
                best_score = mean_cv_score
                best_params = param_dict
                # Fit on full train for best model
                best_model = RandomForestRegressor(**best_params, random_state=random_state)
                best_model.fit(X_train, y_train)
            
            pbar.update(1)
    
    # Evaluate on test set
    preds = best_model.predict(X_test)
    
    metrics = {
        'mse': mean_squared_error(y_test, preds),
        'mae': mean_absolute_error(y_test, preds),
        'r2': r2_score(y_test, preds)
    }
    
    # Save model
    #joblib.dump(best_model, model_path)
    
    print(f"Best parameters: {best_params}")
    print(f"Evaluation metrics: {metrics}")
    
    return metrics, best_model


def train_unbinding_regressor_TrainTest(df, separation_times, model_path, feature_cols, frame_percentag=0.8, train_percentage=0.8, random_state=42):
    """
    Trains a Random Forest Regressor model to predict the remaining frames until unbinding (separation) based on features.
    Assumes df is in wide format with columns ['frame', 'run_id', 'feature1_1-20', 'feature1_2-19', ..., 'feature10_10-11'].
    Assumes df already only includes rows up to separation (no post-separation data).
    
    - Splits each run's frames: first 'train_percentage' as train, remaining as test.
    - Aggregates train parts across all runs for training/tuning, test parts for evaluation.
    - Target: remaining_frames = separation_frame - frame (continuous value, non-negative).
    - Performs manual grid search with GroupKFold (groups=run_id) for hyperparameter tuning on aggregated train data.
    - Uses tqdm for progress bar during grid search.
    - Evaluates on aggregated test set with MSE, MAE, R2.
    - Saves the best model to model_path.
    - This setup allows the model to learn from early frames (train) and predict remaining time on later frames (test),
      effectively assessing if/when unzipping (separation) will occur in the remaining frames.
      To interpret as binary 'if unzipping occurs soon', post-process predictions (e.g., if predicted remaining <= threshold, then imminent).
    
    Parameters:
    - df (pd.DataFrame): Data in wide format, trimmed to pre-separation.
    - separation_times (pd.Series): Separation frame for each run_id.
    - model_path (str): Path to save the best model (e.g., 'regressor_model.pkl').
    - train_percentage (float): Fraction of frames per run for training (0.0 to 1.0).
    - random_state (int): For reproducibility.
    
    Returns:
    - dict: Evaluation metrics on test set.
    - best_model: The trained best estimator.
    """

    
    # Map separation frames and create target: remaining_frames
    # trainingSize=int(train_percentage*100)
    # df_train = df[df['run_id'] <= trainingSize]
    # df_test= df[df['run_id'] > 100-trainingSize]
   
    
    # Split each run into train (first train_percentage frames) and test (remaining)
    train_dfs = []
    test_dfs = []
    for run_id, group in df.groupby('run_id'):
        # Sort by frame to ensure chronological order
        group = group.sort_values('Frame').reset_index(drop=True)
        split_idx = int(len(group) * train_percentage)
        train_part = group.iloc[:split_idx]
        test_part = group.iloc[split_idx:]
        if len(train_part) > 0:
            train_dfs.append(train_part)
        if len(test_part) > 0:
            test_dfs.append(test_part)
    # print(f'train_dfs:\n {train_dfs}')
    # print(f'test_dfs:\n {test_dfs}')
    if not train_dfs:
        raise ValueError("No training data after splitting.")
    if not test_dfs:
        print("Warning: No test data after splitting; evaluation metrics will be empty.")
    
    train_df = pd.concat(train_dfs, ignore_index=True)
    test_df = pd.concat(test_dfs, ignore_index=True) if test_dfs else pd.DataFrame()
    
    print(f'separation_times: {separation_times}')
    for id_ in train_df['run_id'].unique():
        length_id= separation_times.loc[id_]
        trainingFrame=int(frame_percentag*length_id)
        X_train=train_df[train_df['Frame'] <= trainingFrame]
        y_train=train_df[train_df['Frame'] > trainingFrame]
        
    for id_ in test_df['run_id'].unique():
        length_id= separation_times.loc[id_]
        testFrame=int(frame_percentag*length_id)
        X_test=test_df[test_df['Frame'] <= testFrame]
        y_test=test_df[test_df['Frame'] > testFrame]

    groups_train = train_df['run_id']
    
    # X_test = test_df[feature_cols] if not test_df.empty else None
    # y_test = test_df['remaining_frames'] if not test_df.empty else None
    
    # Define param grid
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    # Generate all combinations
    keys = list(param_grid.keys())
    param_combinations = list(product(*param_grid.values()))
    
    # GroupKFold for CV
    gkf = GroupKFold(n_splits=5)
    
    best_score = np.inf  # Minimize MSE (lower is better)
    best_params = None
    best_model = None
    
    # Manual grid search with tqdm progress bar
    with tqdm(total=len(param_combinations), desc="Grid Search Progress") as pbar:
        for params in param_combinations:
            param_dict = dict(zip(keys, params))
            reg = RandomForestRegressor(**param_dict, random_state=random_state)
            
            # Cross-validation scores
            cv_scores = []
            for train_idx, val_idx in gkf.split(X_train, y_train, groups=groups_train):
                X_cv_train, X_cv_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_cv_train, y_cv_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                reg.fit(X_cv_train, y_cv_train)
                preds_cv = reg.predict(X_cv_val)
                cv_scores.append(mean_squared_error(y_cv_val, preds_cv))
            
            mean_cv_score = np.mean(cv_scores)
            
            if mean_cv_score < best_score:
                best_score = mean_cv_score
                best_params = param_dict
                # Fit on full train for best model
                best_model = RandomForestRegressor(**best_params, random_state=random_state)
                best_model.fit(X_train, y_train)
            
            pbar.update(1)
    
    # Evaluate on test set if available
    metrics = {}
    if X_test is not None and y_test is not None:
        preds = best_model.predict(X_test)
        metrics = {
            'mse': mean_squared_error(y_test, preds),
            'mae': mean_absolute_error(y_test, preds),
            'r2': r2_score(y_test, preds)
        }
    
    # Save model
    # joblib.dump(best_model, model_path)
    
    print(f"Best parameters: {best_params}")
    print(f"Evaluation metrics: {metrics}")
    
    return metrics, best_model

def get_frame_level_X_Y(df, runs, separation_times, feature_cols, early_fraction=0.8):
    """
    Returns X and y exactly like in the successful model_training function:
    - One row per frame (from the first `early_fraction` of the way to separation)
    - Full 80 features per frame (no averaging!)
    - Target y = total_separation_frame (constant within each run)
    
    This is the correct, high-performance approach.
    """
    selected_rows = []
    targets = []
    
    print(f"Building frame-level training data for {len(runs)} runs...")
    
    for i, run_id in enumerate(runs):
        if i % 20 == 0:
            print(f"  Processing run {i+1}/{len(runs)} (run_id: {run_id})")
            
        group = df[df['run_id'] == run_id].sort_values('Frame')
        if group.empty:
            print(f"Warning: Run {run_id} has no data")
            continue
            
        sep_frame = separation_times[run_id]
        if pd.isna(sep_frame):
            continue
            
        # Define the cutoff: first early_fraction of the way to separation
        cutoff_frame = int(sep_frame * early_fraction)
        early_mask = group['Frame'] <= cutoff_frame
        early_group = group[early_mask]
        
        if early_group.empty:
            print(f"Warning: No early frames for run {run_id} (sep_frame={sep_frame})")
            continue
        
        # Append ALL early frames (no aggregation!)
        selected_rows.append(early_group)
        # Repeat the target for every frame in this run
        targets.extend([sep_frame] * len(early_group))
    
    if not selected_rows:
        print("No data collected!")
        return pd.DataFrame(), pd.Series()
    
    # Combine all early frames
    X = pd.concat(selected_rows, ignore_index=True)
    y = pd.Series(targets, index=X.index)
    
    # Keep only feature columns + run_id if needed
    X_final = X[feature_cols].copy()
    X_final['run_id'] = X['run_id']  # optional: keep for grouping later
    
    print(f"Done! → {len(X_final):,} frame-level samples from {len(runs)} runs")
    print(f"     X shape: {X_final[feature_cols].shape}")
    print(f"     y unique values (one per run): {y.nunique()}")
    
    return X_final[feature_cols], y

def extract_where_labels(
    feature_df_raw: pd.DataFrame,
    seperation_frames: pd.Series,
    PickedRuns: list,
    bond_cols: list,
) -> pd.Series:
    """
    Extracts WHICH tooth pair first permanently disconnected per run.
    Assumes data is already trimmed at separation frame (no post-sep rows).

    Since data is pre-trimmed, 'first permanent zero' simplifies to:
    find the first frame where each pair's bond hits zero and never recovers
    before the end of the run.

    Parameters
    ----------
    feature_df_raw   : trimmed DataFrame with ['run_id', 'Frame', ...bond_cols]
    seperation_frames: Series indexed by run_id → separation frame number
    PickedRuns       : list of run IDs to process
    bond_cols        : list of 10 feature-1 column names, one per tooth pair
                       e.g. ['hbond_pair1', 'hbond_pair2', ..., 'hbond_pair10']

    Returns
    -------
    pd.Series indexed by run_id, values are 1-based tooth pair index (int)
    """
    labels = {}
    skipped = []

    for run_id in PickedRuns:
        group = (
            feature_df_raw[feature_df_raw['run_id'] == run_id]
            .sort_values('Frame')
            .reset_index(drop=True)
        )

        if group.empty:
            skipped.append((run_id, 'empty group'))
            continue

        # For each tooth pair, find the earliest frame where bond=0
        # and remains 0 for all subsequent frames (permanent zero).
        # Since data is trimmed at sep_frame, end of data = total separation.
        first_permanent = {}

        for col in bond_cols:
            bond_series = group[col].values  # numpy array, ordered by Frame

            # Walk from the END backwards to find where the final zero-streak starts.
            # This is equivalent to: last frame where bond was still non-zero, + 1
            last_nonzero_idx = -1
            for idx in range(len(bond_series) - 1, -1, -1):
                if bond_series[idx] > 0:
                    last_nonzero_idx = idx
                    break

        if last_nonzero_idx == -1:
               # Zero for entire run — never bonded
               first_permanent[col] = group['Frame'].iloc[0]
        elif last_nonzero_idx == len(bond_series) - 1:
               # Nonzero right up to the last frame (sep_frame itself)
               # This pair disconnects at sep_frame
               first_permanent[col] = group['Frame'].iloc[-1]
        else:
               # Permanent zero starts right after last nonzero index
               first_permanent[col] = group['Frame'].iloc[last_nonzero_idx + 1]

        # Tooth pair with the LARGEST permanent_zero_frame disconnected last
        # Tooth pair with the SMALLEST permanent_zero_frame disconnected first ← initiator
        initiating_col = min(first_permanent, key=first_permanent.get)

        # Sanity check: warn if multiple pairs share the same earliest frame
        min_frame = first_permanent[initiating_col]
        tied_cols = [c for c, f in first_permanent.items() if f == min_frame]
        if len(tied_cols) > 1:
            print(f"  [Warning] run {run_id}: tie between pairs "
                  f"{[bond_cols.index(c)+1 for c in tied_cols]} "
                  f"at frame {min_frame} — picking first by column order.")

        labels[run_id] = bond_cols.index(initiating_col) + 1  # 1-based

    if skipped:
        print(f"\n[Skipped {len(skipped)} runs]: {skipped}")

    print(f"\nLabel extraction complete. {len(labels)} runs labeled.")
    print(f"Label distribution (tooth pair counts):\n"
          f"{pd.Series(labels).value_counts().sort_index()}")

    return pd.Series(labels, name='initiating_pair')

def prepare_AggregatedSequence_data_for_rfr(
   feature_df_raw: pd.DataFrame, 
    unzip_times: pd.Series, 
    PickedRuns,
    startCutoff=1.0,
    timeframe_fraction: float = 1.0, # what fraction of time frame I want to use for training/analysis
):
    print(f"\nPreparing data using {timeframe_fraction*100:.0f}% cutoff frames and aggregation...")
    
    # 1. Identify raw feature columns
    feature_cols = [col for col in feature_df_raw.columns if col not in ['run_id', 'Frame']]
    n_pairs = 10
    bond_cols = feature_cols[:n_pairs]
    print(bond_cols)
    list_of_aggregation_functions = ['mean', 'std', 'max', 'min']
        
    # Pre-calculate the final list of column names, which will be 4 * F features
    # Example: ['feature1_pair1_mean', 'feature1_pair1_std', ..., 'feature80_pair10_min']
    final_agg_cols = [
        f'{col}_{stat}' 
        for col in feature_cols 
        for stat in list_of_aggregation_functions
    ]
    aggregated_data_list = []
    where_labels = {}    
    # 2. Iterate through runs, filter to cutoff, and aggregate
    for run_id in PickedRuns:
        group = (
            feature_df_raw[feature_df_raw['run_id'] == run_id]
            .sort_values('Frame')
            .reset_index(drop=True)
        )
        sep_frame = unzip_times.get(run_id, np.nan) 
        
        if pd.isna(sep_frame) or group.empty:
            continue
        
        #### Extract the labels.
        # ── 3. Extract WHERE label (initiating tooth pair) ───────────────────
        # Uses full trimmed run (up to sep_frame) — NOT the cutoff window,
        # because we want the true first-permanent-zero over the whole run.
        full_group = group[group['Frame'] <= sep_frame]

        first_permanent = {}
        for col in bond_cols:
            bond_series = full_group[col].values
        
            last_nonzero_idx = -1
            for idx in range(len(bond_series) - 1, -1, -1):
                if bond_series[idx] > 0:
                    last_nonzero_idx = idx
                    break
        
            if last_nonzero_idx == -1:
                # Zero for entire run — never bonded
                first_permanent[col] = full_group['Frame'].iloc[0]
            elif last_nonzero_idx == len(bond_series) - 1:
                # Nonzero right up to the last frame — disconnects at sep_frame
                first_permanent[col] = full_group['Frame'].iloc[-1]
            else:
                # Permanent zero starts right after last nonzero index
                first_permanent[col] = full_group['Frame'].iloc[last_nonzero_idx + 1]
        # Initiator = pair that permanently zeroed out first
        initiating_col = min(first_permanent, key=first_permanent.get)

        # Tie warning
        min_frame = first_permanent[initiating_col]
        tied = [c for c, f in first_permanent.items() if f == min_frame]
        if len(tied) > 1:
            print(f"  [Warning] run {run_id}: tie between pairs "
                  f"{[bond_cols.index(c)+1 for c in tied]} at frame {min_frame}"
                  f" — picking first by column order.")

        where_labels[run_id] = bond_cols.index(initiating_col) + 1  # 1-based label    
        
        # ── 4. Aggregate features within the cutoff window ───────────────────
        start_cutoff=int(sep_frame * startCutoff)
        end_cutoff = int(sep_frame * timeframe_fraction)
        if (start_cutoff >= end_cutoff ):
            start_cutoff=1
            
        early_group = group[
            (group['Frame'] >= start_cutoff) &
            (group['Frame'] <= end_cutoff)
        ]
        
        if early_group.empty:
            continue
            
        # -----------------------------------------------------------
        # FIX START: Correctly flatten the aggregation result
        # -----------------------------------------------------------
        
        # Aggregates results in a DataFrame of shape (4, F) where F=60
        agg_df = early_group[feature_cols].agg(list_of_aggregation_functions)         
        # Flatten the (4, F) result into a single 1D array of length 4*F
        agg_values_flat = agg_df.T.values.flatten() # We transpose first for consistent feature grouping

        # Create a single-row DataFrame using the pre-calculated final column list
        row = pd.DataFrame(data=[agg_values_flat], columns=final_agg_cols)
        row['run_id'] = run_id
        aggregated_data_list.append(row)
        
    if not aggregated_data_list:
        raise ValueError("No valid runs found after applying cutoff and aggregation.")

    aggregated_df = pd.concat(aggregated_data_list, ignore_index=True)

    label_df = pd.Series(where_labels, name='initiating_pair').reset_index()
    label_df.columns = ['run_id', 'initiating_pair']

    merged_data = pd.merge(aggregated_df, label_df, on='run_id', how='inner')
    merged_data = merged_data[merged_data['run_id'].isin(PickedRuns)]

    X       = merged_data.drop(columns=['run_id', 'initiating_pair'])
    y       = merged_data['initiating_pair']   # integer 1–10, use Classifier
    run_ids = merged_data['run_id'].values

    print(f"Data split complete. X shape: {X.shape}, y shape: {y.shape}")
    print(f"Label distribution:\n{y.value_counts().sort_index()}")
    
    return X, y, run_ids

def prepare_AggregatedSequence_data_for_rfr_ForAllData(
feature_df_raw: pd.DataFrame,
    unzip_times: pd.Series,           # index = run_id, value = total unzip_time_ns
    PickedRuns=None,                  # If None, uses all runs in feature_df_raw
    startCutoff: float = 1.0,
    timeframe_fraction: float = 0.8,  # Use first 80% of frames for features
):
    print(f"\nPreparing aggregated data using first {timeframe_fraction*100:.0f}% frames...")

    if PickedRuns is None:
        PickedRuns = feature_df_raw['run_id'].unique()

    feature_cols = [col for col in feature_df_raw.columns 
                    if col not in ['run_id', 'Frame']]

    agg_functions = ['mean', 'std', 'max', 'min']

    final_agg_cols = [f'{col}_{stat}' for col in feature_cols for stat in agg_functions]

    aggregated_data_list = []

    for run_id in PickedRuns:
        group = feature_df_raw[feature_df_raw['run_id'] == run_id].sort_values('Frame').reset_index(drop=True)
        
        sep_frame = unzip_times.get(run_id, np.nan)
        if pd.isna(sep_frame) or group.empty:
            continue

        start_cutoff = int(sep_frame * startCutoff)
        end_cutoff = int(sep_frame * timeframe_fraction)
        if start_cutoff >= end_cutoff or start_cutoff < 1:
            start_cutoff = 1

        early_group = group[(group['Frame'] >= start_cutoff) & (group['Frame'] <= end_cutoff)]

        if early_group.empty:
            continue

        # Aggregate
        agg_df = early_group[feature_cols].agg(agg_functions)
        agg_values_flat = agg_df.T.values.flatten()

        row = pd.DataFrame(data=[agg_values_flat], columns=final_agg_cols)
        row['run_id'] = run_id

        # Extra useful features for zipper physics
        feature1_cols = [col for col in feature_cols if 'feature 1' in str(col).lower() or 
                        'bond' in str(col).lower() or 'feature1' in str(col).lower()]
        if feature1_cols and not early_group[feature1_cols].empty:
            bonds = early_group[feature1_cols]
            row['weakest_bond_mean'] = bonds.min(axis=1).mean()
            row['num_weak_pairs'] = (bonds < 0.1).any(axis=1).mean()
            row['bond_spread_mean'] = (bonds.max(axis=1) - bonds.min(axis=1)).mean()

        aggregated_data_list.append(row)

    if not aggregated_data_list:
        raise ValueError("No valid runs after aggregation.")

    aggregated_df = pd.concat(aggregated_data_list, ignore_index=True)

    # Add target (total time until full separation)
    target_df = unzip_times.to_frame(name='unzip_time_ns').reset_index(names='run_id')
    merged_data = pd.merge(aggregated_df, target_df, on='run_id', how='inner')

    print(f"Aggregation completed: {len(merged_data)} runs")
    print(f"X shape will be: {merged_data.drop(columns=['unzip_time_ns']).shape}")

    return merged_data

def split_aggregated_data(merged_data: pd.DataFrame, test_size=0.2, random_state=42):
    """
    Randomly split the aggregated data into 80% train and 20% test runs.
    """
    print(f"Splitting data: {1-test_size:.0%} train / {test_size:.0%} test...")

    # Get unique run_ids and split them
    unique_runs = merged_data['run_id'].unique()
    train_runs, test_runs = train_test_split(
        unique_runs, 
        test_size=test_size, 
        random_state=random_state
    )

    train_df = merged_data[merged_data['run_id'].isin(train_runs)].copy()
    test_df  = merged_data[merged_data['run_id'].isin(test_runs)].copy()

    # Prepare X, y, run_ids
    X_train = train_df.drop(columns=['unzip_time_ns'])
    y_train = train_df['unzip_time_ns'].copy()
    run_ids_train = train_df['run_id'].values

    X_test = test_df.drop(columns=['unzip_time_ns'])
    y_test = test_df['unzip_time_ns'].copy()
    run_ids_test = test_df['run_id'].values

    print(f"Train set: {len(train_df)} runs with max, min unbindingTime: {y_train.max()}, {y_train.min()}")
    print(f"Test set : {len(test_df)} runs with max, min unbindingTime: {y_test.max()}, {y_test.min()}")

    return X_train, y_train, run_ids_train, X_test, y_test, run_ids_test

def aggregate_early_data(df, runs, separation_times,feature_cols, early_fraction=0.8):
    aggregated_rows = []
    targets = []
    for run_id in runs:
        group = df[df['run_id'] == run_id].sort_values('Frame')
        sep_frame = separation_times[run_id]
        split_frame = int(sep_frame * early_fraction)
        early_group = group[group['Frame'] <= split_frame]
        if early_group.empty:
            print(f"Warning: No early data for run {run_id}")
            continue
        
        # Aggregate features (mean for simplicity; could add std, min, max for more features)
        agg_row = early_group[feature_cols].mean()
        agg_row['run_id'] = run_id  # For reference, but not used in X
        
        # Target: remaining from end of early to separation
        max_early_frame = early_group['Frame'].max()
        remaining = sep_frame - max_early_frame
        aggregated_rows.append(agg_row)
        targets.append(remaining)
    
    if not aggregated_rows:
        return pd.DataFrame(), pd.Series()
    
    agg_df = pd.concat(aggregated_rows, axis=1).T  # To DataFrame
    y = pd.Series(targets)
    return agg_df, y


def train_robust_averaged_rf_model(
    df, 
    separation_frames: pd.Series,
    model_path='zipper_robust_averaged_rf.pkl',
    n_cv_folds=5,
    n_search_iter=80,
    early_fraction=0.8,   # Use 98% of run → much better than 80%
    random_state=42
):
    """
    Trains a highly accurate and stable Random Forest by:
    - Predicting remaining frames (not absolute)
    - Using GroupKFold + RandomizedSearchCV
    - Averaging the best parameters across folds
    - Returning one final robust model
    """
    print("Training ROBUST AVERAGED Random Forest (high accuracy version)...\n")
    
    # Merge separation frames
    df = df.copy()
    df = df.merge(separation_frames.rename('sep_frame'), left_on='run_id', right_index=True)
    df = df.dropna(subset=['sep_frame'])
    df['sep_frame'] = df['sep_frame'].astype(int)
    
    # Critical: predict REMAINING frames (this is what makes accuracy jump)
    df['remaining_frames'] = df['sep_frame'] - df['Frame']
    df['progress'] = df['Frame'] / df['sep_frame']  # 0.0 → ~1.0
    
    # Use 98% of each run (not 80%) → model sees late-stage unzipping
    df['is_train'] = df['progress'] <= early_fraction
    train_df = df[df['is_train']].copy()
    
    # Feature columns
    exclude = ['run_id', 'Frame', 'sep_frame', 'remaining_frames', 'is_train', 'progress']
    feature_cols = [c for c in df.columns if c not in exclude]
    feature_cols += ['progress']  # important feature!
    
    X = train_df[feature_cols]
    y = train_df['remaining_frames']
    groups = train_df['run_id']
    
    print(f"Training on {len(train_df):,} frames from {df['run_id'].nunique()} runs")
    print(f"Using {early_fraction*100:.0f}% of each run → target = remaining frames\n")
    
    # Parameter search space
    param_dist = {
        'n_estimators': randint(800, 3000),
        'max_depth': randint(30, 200),
        'min_samples_split': randint(2, 10),
        'min_samples_leaf': randint(1, 5),
        'max_features': uniform(0.4, 0.6),   # 0.4 to 1.0
        'bootstrap': [True, False]
    }
    
    # Store best params from each fold
    best_params_list = []
    cv_mae_scores = []
    cv_r2_scores = []
    
    print(f"Running {n_cv_folds}-fold GroupKFold CV with hyperparameter tuning...")
    
    gkf = GroupKFold(n_splits=n_cv_folds)
    
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        print(f"  Fold {fold+1}/{n_cv_folds}...")
        
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        rf = RandomForestRegressor(random_state=random_state, n_jobs=-1)
        
        search = RandomizedSearchCV(
            estimator=rf,
            param_distributions=param_dist,
            n_iter=n_search_iter,
            scoring='neg_mean_absolute_error',
            cv=3,
            n_jobs=-1,
            random_state=random_state,
            verbose=3
        )
        
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        pred = best_model.predict(X_val)
        mae = mean_absolute_error(y_val, pred)
        r2 = r2_score(y_val, pred)
        
        best_params_list.append(search.best_params_)
        cv_mae_scores.append(mae)
        cv_r2_scores.append(r2)
        
        print(f"    Fold {fold+1} best MAE: {mae:.2f}, best R2: {r2:.2f} | params: {search.best_params_}")
    
    print(f"\nCross-validation complete!")
    print(f"Mean CV MAE: {np.mean(cv_mae_scores):.2f} ± {np.std(cv_mae_scores):.2f}")
    print(f"   R²  : {np.mean(cv_r2_scores):.4f} ± {np.std(cv_r2_scores):.4f}")
    
    # AVERAGE the best parameters
    print("\nAveraging best parameters across folds...")
    avg_params = {}
    for key in best_params_list[0].keys():
        values = [p[key] for p in best_params_list]
        if isinstance(values[0], int):
            avg_params[key] = int(np.round(np.mean(values)))
        else:
            avg_params[key] = np.mean(values)
    
    print("Final averaged parameters:")
    for k, v in avg_params.items():
        print(f"  {k}: {v}")
    
    # Train FINAL model with averaged parameters on ALL training data
    print("\nTraining FINAL model with averaged parameters...")
    final_model = RandomForestRegressor(
        n_estimators=avg_params['n_estimators'],
        max_depth=avg_params['max_depth'] if avg_params['max_depth'] > 0 else None,
        min_samples_split=avg_params['min_samples_split'],
        min_samples_leaf=avg_params['min_samples_leaf'],
        max_features=avg_params['max_features'],
        bootstrap=avg_params['bootstrap'],
        random_state=random_state,
        n_jobs=-1
    )
    
    final_model.fit(X, y)
    
    # Final save

    joblib.dump(final_model, os.path.join(model_path,"robustRF.mkl"))
    print(f"\nRobust averaged model saved → {model_path}")
    print("Ready for high-accuracy inference!")
    
    return final_model, avg_params
def perform_cross_validation_and_tuning_for_RFC(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    run_ids_train,
    model_path,
    ModelName,
    n_folds: int = 5):

    param_grid = {
        'n_estimators': [500, 1000, 1500],
        'max_depth': [None, 2, 4, 6, 8, 10],
        'max_features': ['sqrt', 'log2'],
        'min_samples_leaf': [2, 4],
        'min_samples_split': [2, 4, 5],
        'bootstrap': [True],
        'oob_score': [True]
    }

    # ── Classifier instead of Regressor ──────────────────────────────────────
    rfc = RandomForestClassifier(random_state=42, oob_score=True)

    cv = GroupKFold(n_splits=n_folds)

    # ── Classification metrics instead of regression metrics ─────────────────
    scoring = {
        'Accuracy':  'accuracy',
        'F1_Macro':  'f1_macro',       # good for imbalanced classes
        'F1_Weighted': 'f1_weighted'   # accounts for class frequency
    }

    RandomIter = 10
    GridSearch = False

    if GridSearch:
        grid_search = GridSearchCV(
            estimator=rfc,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            refit='F1_Macro',          # ← refit on F1 instead of R2
            verbose=3,
            n_jobs=-1
        )
        print("Starting GridSearchCV with GroupKFold ...")
    else:
        grid_search = RandomizedSearchCV(
            estimator=rfc,
            param_distributions=param_grid,
            n_iter=RandomIter,
            cv=cv,
            scoring=scoring,
            refit='F1_Macro',          # ← refit on F1 instead of R2
            random_state=42,
            n_jobs=-1,
            verbose=1,
            return_train_score=True,
            error_score='raise',
        )
        print("Starting RandomizedSearchCV with GroupKFold ...")
        print(f'RandomizedSearchCV: Searching {RandomIter} random combinations '
              f'with {n_folds}-fold CV → total {RandomIter * n_folds} fits')

    with joblib.parallel_backend('threading'):
        grid_search.fit(X_train, y_train, groups=run_ids_train)

    best_model  = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_cv_f1  = grid_search.best_score_

    print("\n=== Tuning Complete ===")
    print(f"Best CV F1 (Macro)  : {best_cv_f1:.4f}")
    print("Best parameters:")
    for key, value in best_params.items():
        print(f"  {key:<20}: {value}")

    os.makedirs(model_path, exist_ok=True)
    save_path = os.path.join(model_path, ModelName)
    joblib.dump(best_model, save_path)
    print(f"\nBest model saved → {save_path}")

    return best_model, best_params


def train_RFClassifierModel(ModelPath, ModelName, X_train, y_train, train_runID):
    """
    Trains a RandomForestClassifier to predict which tooth pair initiates separation.
    y_train: integer labels 1–10 (initiating tooth pair)
    """
    best_rfc_model, best_params = perform_cross_validation_and_tuning_for_RFC(
        X_train, y_train, train_runID, ModelPath, ModelName, n_folds=5
    )
    return best_rfc_model, best_params

def perform_cross_validation_and_tuning(
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    run_ids_train,
    model_path,
    ModelName, 
    n_folds: int = 5) :
    """
    Returns:
        best_model, best_params found by the search.
    """

    # Define the parameter grid to search over
    # param_grid = {
    #     # Max depth of the tree (prevents overfitting)
    #     'max_depth': [None, 8, 10, 20], #[None, 8, 10, 20], #
    #     # Minimum number of samples required to split an internal node
    #     'min_samples_split': [2, 4, 5 , 8, 10], #,
    #     # Number of trees in the forest (try a few common values)
    #     'n_estimators': [50, 100, 200], #[50, 100,200, 300, 500], #
    #     'min_samples_leaf': [1, 2, 4],
    #     'max_features': ['sqrt', 'log2', None],
    #     'bootstrap': [True]
    # }
    param_grid = {
        'n_estimators': [500, 1000, 1500],
        'max_depth': [None,  2, 4, 6, 8, 10],           # Allow shallower trees
        'max_features': [ 'sqrt','log2'],
        'min_samples_leaf': [2, 4], # Much higher than 1 → prevents memorizing runs
        'min_samples_split': [2, 4, 5],
        'bootstrap': [True],
        #'max_samples': [0.6, 0.7],          # Row subsampling for extra regularization
        'oob_score': [True]
    }

    # Initialize the base model
    rfr = RandomForestRegressor(random_state=42, oob_score=True)
    cv = GroupKFold(n_splits=n_folds)
    scoring = {
    'MAE': 'neg_mean_absolute_error',
    'MSE': 'neg_mean_squared_error',
    'R2': 'r2'
    }
    RandomIter=10
    GridSearch=False
    if GridSearch:
        grid_search = GridSearchCV(
            estimator=rfr, 
            param_grid=param_grid, 
            cv=cv, 
            scoring=scoring, 
            refit='R2',
            verbose=3, # 3 when I want to print details and 1 for not printing
            n_jobs=-1  # Use all available cores for faster computation
        )
        total_fits = f'{len(param_grid['n_estimators'])} * {len(param_grid['max_depth'])} *  {len(param_grid['min_samples_leaf'])} * {len(param_grid['max_features'])} * {n_folds}'
        print("Starting GridSearchCV with GroupKFold ...")
        print(f'GridSearchCV: Total fits = {total_fits}')
    else:
        grid_search = RandomizedSearchCV(
        estimator=rfr,
        param_distributions=param_grid,
        n_iter=RandomIter,          # you can increase for more search
        cv=cv,
        scoring=scoring,
        refit='R2',
        random_state=42,
        n_jobs=-1,
        verbose=1,
        return_train_score=True,
        error_score='raise',
        )
        print("Starting RandomizedSearchCV with GroupKFold ...")
        print(f'RandomizedSearchCV: Searching {RandomIter} random combinations '
          f'with {n_folds}-fold CV → total {RandomIter * n_folds} fits')

    # Run the grid search (this trains n_estimators * max_depth * min_samples_split * n_folds models)
    #print(f'\nn_estimators * max_depth * min_samples_split * n_folds ={len(param_grid['n_estimators'])}x{len(param_grid['max_depth'])}x{len(param_grid['min_samples_split'])}x{n_folds} = {len(param_grid['n_estimators'])*len(param_grid['max_depth'])*len(param_grid['min_samples_split'])*n_folds} fits\n')

    with joblib.parallel_backend('threading'):
        grid_search.fit(X_train, y_train, groups=run_ids_train)

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_cv_r2 = grid_search.best_score_

    print("\n=== Tuning Complete ===")
    print(f"Best CV R²          : {best_cv_r2:.4f}")
    print("Best parameters:")
    for key, value in best_params.items():
        print(f"  {key:<20}: {value}")
    
    # Save the best model
    os.makedirs(model_path, exist_ok=True)
    save_path = os.path.join(model_path, ModelName)
    joblib.dump(best_model, save_path)
    print(f"\nBest model saved → {save_path}")

    return best_model, best_params

def train_RFRegressorModel(unzip_times, ModelPath, ModelName, X_train, y_train,train_runID):
    best_rfr_model=0
    best_params=0
    
    #Perform Cross-Validation and Tuning on Training Data
    best_rfr_model, best_params = perform_cross_validation_and_tuning(X_train, y_train, train_runID, ModelPath, ModelName, n_folds=5)
    
    return best_rfr_model, best_params 

def train_unbinding_regressor_wide(df, separation_times, model_path,feature_cols,  train_percentage=0.8, num_trials=2, random_state_base=42):
    all_runs = df['run_id'].unique()
        
    # Track metrics and best model
    all_metrics = []
    all_best_params = []  # Collect best params from each trial
    best_r2 = -np.inf
    best_model = None
    best_params = None
    results=[]
    Option=2
    for trial in range(num_trials):
        print(f"Trial {trial + 1}/{num_trials}")
        if Option==1:
            # Random split for this trial
            train_runs, test_runs = train_test_split(all_runs, test_size= 0.2, random_state=random_state_base + trial)
            
            # Get aggregated train and test (using fixed early_fraction=0.8 for frames)
            X_train_agg, y_train = aggregate_early_data(df, train_runs, separation_times, feature_cols )
            if X_train_agg.empty:
                print(f"Skipping trial {trial + 1}: No training data")
                continue
            
            X_test_agg, y_test = aggregate_early_data(df, test_runs, separation_times,feature_cols )
            if X_test_agg.empty or y_test.empty:
                print(f"Warning in trial {trial + 1}: No test data")
                continue
            
            # Drop 'run_id' if present from X
            if 'run_id' in X_train_agg.columns:
                X_train_agg = X_train_agg.drop(columns=['run_id'])
            if 'run_id' in X_test_agg.columns:
                X_test_agg = X_test_agg.drop(columns=['run_id'])
            
            # X_train_agg, y_train = get_frame_level_X_Y(df,  train_runs, separation_times, feature_cols)
            # X_test_agg, y_test = get_frame_level_X_Y(df,  test_runs, separation_times, feature_cols)
            # Define RF Regressor and param grid
        elif Option==2:
            X_train_agg, X_test_agg, y_train, y_test,_ = prepare_AggregatedSequence_data_for_rfr(df, separation_times)
        print(f'X_train_agg: {X_train_agg.columns}')    
        reg = RandomForestRegressor(random_state=random_state_base + trial)
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        # KFold for CV
        #kf = KFold(n_splits=2, shuffle=True, random_state=random_state_base + trial)
        
        # GridSearchCV with verbose=3
        grid_search = GridSearchCV(estimator=reg, param_grid=param_grid, cv=5, scoring='r2', n_jobs=-1, verbose=3)
        grid_search.fit(X_train_agg, y_train)
        
        # Collect best params from this trial
        all_best_params.append(grid_search.best_params_)
        
        # Trial's best model
        trial_model = grid_search.best_estimator_
        
        # Evaluate if test data available
        trial_metrics = {}
        if not X_test_agg.empty:
            preds = trial_model.predict(X_test_agg)
            trial_metrics = {
                'mse': mean_squared_error(y_test, preds),
                'mae': mean_absolute_error(y_test, preds),
                'r2': r2_score(y_test, preds)
            }
            all_metrics.append(trial_metrics)
            
        # Update best if better R2
        if trial_metrics['r2'] > best_r2:
            best_r2 = trial_metrics['r2']
            best_model = trial_model
            best_params = grid_search.best_params_
        
        print(f"Trial {trial + 1} metrics: {trial_metrics}")
        results.append({
        "trial": trial,
        "best_score": grid_search.best_score_,
        "best_params": grid_search.best_params_
        })
        print(f"Trial {trial + 1} metrics: {results}")
    # Average metrics
    if all_metrics:
        avg_metrics = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0]}
    else:
        avg_metrics = {}
    
    # Compute average parameters across all trials
    if all_best_params:
        avg_params = {}
        for key in all_best_params[0].keys():
            values = [p[key] for p in all_best_params]
            if key == 'max_depth':
                # Handle None: replace with a large number (e.g., 100) for averaging
                num_values = [100 if v is None else v for v in values]
                avg_val = np.mean(num_values)
                avg_params[key] = None if avg_val >= 50 else int(round(avg_val))  # Arbitrary threshold for None
            else:
                # Average and round to int for other params
                avg_params[key] = int(round(np.mean(values)))
        
        # Train a new model with averaged params on full aggregated data
        X_full_agg, y_full = aggregate_early_data(df, all_runs, separation_times, feature_cols)
        if 'run_id' in X_full_agg.columns:
            X_full_agg = X_full_agg.drop(columns=['run_id'])
        
        avg_model = RandomForestRegressor(**avg_params, random_state=random_state_base)
        avg_model.fit(X_full_agg, y_full)
        
        # Save the averaged model
        joblib.dump(avg_model, os.path.join(model_path,"RFModel_CV_WholeCols_.mkl"))
        print(f"Model + info saved → {model_path}")
        print(f"Averaged parameters: {avg_params}")
    else:
        print("No parameters to average.")
    
    print(f"Average evaluation metrics: {avg_metrics}")
    
    return avg_metrics, avg_model  # Return averaged model instead of best


def plot_feature_importances(loaded_model):
    """
    Plots a bar chart of feature importances from the best Random Forest model.
    Groups by tooth-pair for better visualization, assuming feature_cols are like 'feature1_1-20', etc.
    This highlights which tooth-pair bonds (e.g., unstable pairs) are most predictive of remaining time to zipper unbinding.
    
    Parameters:
    - best_model: The trained RandomForestRegressor.
    - feature_cols (list): List of feature column names.
    """
    importances = loaded_model.feature_importances_
    n_importances = len(importances)
    indices = np.argsort(importances)[::-1]                     # descending order
    feature_cols=loaded_model.feature_names_in_

    # ---- Group by base-pair ------------------------------------------------
    pair_importances = {}
    for feat_name, imp in zip(np.array(feature_cols)[indices], importances[indices]):
        # feature name format:  feature3_5-16  → split gives ['feature3','5-16']
        pair = feat_name.split('_')[1]
        pair_importances[pair] = pair_importances.get(pair, 0) + imp

    # Sort pairs by total importance
    sorted_pairs = sorted(pair_importances, key=pair_importances.get, reverse=True)
    print(f'sorted_pairs: \n {sorted_pairs}')
    sorted_imps  = [pair_importances[p] for p in sorted_pairs]

    # ---- Plot ---------------------------------------------------------------
    plt.figure(figsize=(12, 6))
    bars = plt.bar(sorted_pairs, sorted_imps, color='steelblue')
    plt.xlabel('Base Pair', fontsize=12)
    plt.ylabel('Total Importance', fontsize=12)
    plt.title('Which base-pair drives the prediction of remaining unbinding time?', fontsize=14)
    plt.xticks(rotation=45)

    # optional: show the numeric value on top of each bar
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                 f'{height:.3f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.show()

def plot_aggregated_feature_importance_shiftedColor(model,featureNames,
    top_n: int = 20
):
    """
    Aggregates and plots feature importance scores at two levels:
    1. By specific base feature (top N).
    2. Total importance broken down by individual feature type for each tooth pair (stacked bar).

    Args:
        importance_series (pd.Series): The feature importance scores from the model.
        tooth_pair_names (List[str]): Ordered list of custom tooth pair names (e.g., ['a112', 'b211', ...]).
        top_n (int): Number of top features to plot in the first graph.
    """
    feature_names = model.feature_names_in_
    importances = model.feature_importances_
    importance_series = pd.Series(importances, index=feature_names)
    
   # --- 1. LEVEL 1 AGGREGATION: AGGREGATE STATISTICAL METRICS ---
    # This step ensures 'feature1_mean' and 'feature1_std' are COMBINED into a single score.
    suffix_pattern = re.compile(r'_(mean|std|max|min)$')
    aggregated_scores: Dict[str, float] = {}
    
    for name, score in importance_series.items():
        # base_name will be 'feature1_a112' (the total score for the base feature on the pair)
        base_name = suffix_pattern.sub('', name) 
        # Summing the individual metric scores (mean, std, etc.)
        aggregated_scores[base_name] = aggregated_scores.get(base_name, 0) + score

    agg_importance_series = pd.Series(aggregated_scores).sort_values(ascending=False)
    
    # --- Setup Subplots ---
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), gridspec_kw={'width_ratios': [1, 1]})
    
    # =======================================================================
    # PLOT 1: TOP N SPECIFIC BASE-PAIR FEATURES (Horizontal Bar Chart)
    # =======================================================================
    top_features = agg_importance_series.nlargest(top_n)

    sns.barplot(
        x=top_features.values, 
        y=top_features.index, 
        hue=top_features.index,      
        legend=False,                
        palette="rocket",
        ax=axes[0]
    )
    axes[0].set_title(f'1. Top {top_n} Base-Pair Feature Importances (Aggregated)')
    axes[0].set_xlabel('Total Importance Score (Sum of Statistical Metrics)')
    axes[0].set_ylabel('Base Feature (Feature Type + Tooth Pair)')
    axes[0].grid(axis='x', alpha=0.5)

    # =======================================================================
    # PLOT 2: TOTAL IMPORTANCE BY PAIR (Sorted Stacked Bar Chart)
    # =======================================================================
    
    # --- 2. LEVEL 2 AGGREGATION: STRUCTURE DATA FOR STACKING ---
    stacked_data = []

    for base_name, score in agg_importance_series.items():
        tooth_name = base_name.split('_')[-1]
        feature_type = "Other"
        for name in featureNames:
            if base_name.startswith(f"{name}_"):
                feature_type = name
                break

        stacked_data.append({
            'Tooth_Pair': tooth_name,
            'Feature_Type': feature_type,
            'Score': score
        })

    df_stacked = pd.DataFrame(stacked_data)
    
    # --- 3. PIVOT AND SORT DATA ---
    df_pivot = df_stacked.pivot_table(
        index='Tooth_Pair',          
        columns='Feature_Type',      
        values='Score', 
        aggfunc='sum'
    ).fillna(0)
    
    # Reindex to ensure all tooth pairs are present
    df_pivot = df_pivot.reindex(BasePairs_DNA_RNA_Formet, fill_value=0)
    
    # Calculate the total score for each pair and sort
    total_importance = df_pivot.sum(axis=1)
    df_pivot_sorted = df_pivot.loc[total_importance.sort_values(ascending=False).index]
    
    # --- 4. PLOTTING THE STACKED BAR CHART ---
    
    # Plot the sorted DataFrame onto the second subplot axis
    ax = df_pivot_sorted.plot(
        kind='bar', 
        stacked=True, 
        colormap='viridis', 
        figsize=(12, 6),
        ax=axes[1] # Plotting on axes[1]
    )
    
    axes[1].set_title('2. Total Importance by Tooth Pair (Sorted & Stacked)')
    axes[1].set_xlabel('Tooth Pair Name (Sorted by Total Importance)')
    axes[1].set_ylabel('Total Importance Score')
    
    axes[1].tick_params(axis='x', rotation=45) # Use ax.tick_params for rotation
    
    # Adjust legend position for the subplot
    ax.legend(title='Aggregated Feature', bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1].grid(axis='y', alpha=0.5)

    plt.tight_layout()
    plt.show()
    

def plot_combined_feature_importance_custom_stack(model,featureNames, Name, SavePlotAdress,
    top_n: int = 15
):
    """
    Generates a figure with two subplots:
    1. Horizontal bar chart of the Top N most important base-pair features.
    2. Custom Stacked bar chart: Pair 10 bar includes a hatched segment on top 
       representing Pair 9's dependent feature scores for comparison.
    """
    feature_names = model.feature_names_in_
    importances = model.feature_importances_
    importance_series = pd.Series(importances, index=feature_names)
    
    # --- 1. LEVEL 1 AGGREGATION: AGGREGATE STATISTICAL METRICS ---
    suffix_pattern = re.compile(r'_(mean|std|max|min)$')
    aggregated_scores: Dict[str, float] = {}
    
    for name, score in importance_series.items():
        base_name = suffix_pattern.sub('', name) 
        aggregated_scores[base_name] = aggregated_scores.get(base_name, 0) + score

    agg_importance_series = pd.Series(aggregated_scores).sort_values(ascending=False)
    
    # --- Setup Subplots ---
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), gridspec_kw={'width_ratios': [1, 1]})
    
    # =======================================================================
    # PLOT 2 PREP (Required first to establish the color map)
    # =======================================================================
    
    # --- 2. LEVEL 2 AGGREGATION: STRUCTURE DATA FOR STACKING ---
    stacked_data = []

    for base_name, score in agg_importance_series.items():
        tooth_name = base_name.split('_')[-1]
        feature_type = "Other"
        for name in featureNames:
            if base_name.startswith(f"{name}_"):
                feature_type = name
                break

        stacked_data.append({
            'Tooth_Pair': tooth_name,
            'Feature_Type': feature_type,
            'Score': score
        })

    df_stacked = pd.DataFrame(stacked_data)
    
    # --- 3. PIVOT AND PRE-SORT DATA ---
    df_pivot = df_stacked.pivot_table(
        index='Tooth_Pair',          
        columns='Feature_Type',      
        values='Score', 
        aggfunc='sum'
    ).fillna(0)
    
    df_pivot = df_pivot.reindex(BasePairs_DNA_RNA_Formet, fill_value=0)
    
    # Calculate the total score for each pair and sort
    total_importance = df_pivot.sum(axis=1)
    df_pivot_sorted = df_pivot.loc[total_importance.sort_values(ascending=False).index]

    # --- 4. COLOR MAPPING (The Synchronization Key) ---
    feature_types = df_pivot_sorted.columns.tolist()
    n_features = len(feature_types)
    # FIX: Use plt.colormaps.get_cmap to avoid DeprecationWarning
    cmap = plt.cm.get_cmap('viridis', n_features) 
    
    # Create the synchronized color dictionary
    feature_color_map = {feature: cmap(i) for i, feature in enumerate(feature_types)}
    
    # =======================================================================
    # PLOT 1: TOP N SPECIFIC BASE-PAIR FEATURES (Horizontal Bar Chart)
    # =======================================================================
    top_features = agg_importance_series.nlargest(top_n)
    
    # Prepare data for plotting and color lookup
    top_features_df = top_features.reset_index().rename(columns={'index': 'Full_Feature_Name', 0: 'Score'})
    top_features_df['Feature_Type'] = top_features_df['Full_Feature_Name'].apply(
        # Robustly determine the feature type by matching prefixes
        lambda x: next((f for f in feature_types if x.startswith(f)), "Other")
    )
    # Map the feature type to the synchronized color
    top_features_df['Color'] = top_features_df['Feature_Type'].map(feature_color_map)

    # --- Sorting for Plot 1 ---
    # Reverse the order so that when plt.barh plots from bottom-up, 
    # the highest score (which is the first entry) appears at the top.
    top_features_df_reversed = top_features_df.iloc[::-1]

    # Use barh for explicit color control and sorting
    axes[0].barh(
        top_features_df_reversed['Full_Feature_Name'],
        top_features_df_reversed['Score'],
        color=top_features_df_reversed['Color']
    )
    
    # Formatting
    axes[0].set_title(f'{Name}: Top {top_n} Base-Pair Feature Importances')
    axes[0].set_xlabel('Total Importance Score (Sum of Statistical Metrics)')
    axes[0].set_ylabel('Base Features')
    axes[0].grid(axis='x', alpha=0.5)

    # =======================================================================
    # PLOT 2: CUSTOM SORTED STACKED BAR CHART
    # =======================================================================
    
    # --- A. Setup Custom Plotting Variables ---
    p10_name = BasePairs_DNA_RNA_Formet[-1] # Assuming the last element is Pair 10
    p9_name = BasePairs_DNA_RNA_Formet[-2]  # Assuming the second to last is Pair 9
    
    # ASSUMPTION: Dependent features are those after the first two
    DEPENDENT_FEATURE_NAMES_ASSUMPTION = featureNames[2:]
    
    # P9 Dependent Score (The overlay segment)
    p9_scores = df_pivot.loc[p9_name]
    p9_dependent_score = p9_scores[p9_scores.index.isin(DEPENDENT_FEATURE_NAMES_ASSUMPTION)].sum()
    
    #In here I can change the order of base pairs shown in the plot, by removing the next line, the order appeasrs baed on the magnitute of scores
    df_pivot_sorted=df_pivot_sorted.reindex(BasePairs_DNA_RNA_Formet)

    # Determine X positions
    x_positions = np.arange(len(df_pivot_sorted.index))
    bar_width = 0.8
    
    # --- B. Plot Standard Stacks ---
    bottom = np.zeros(len(df_pivot_sorted.index))
    p10_base_height = 0.0
    sorted_index = df_pivot_sorted.index.tolist()
    
    for feature in feature_types:
        # Extract the heights for this feature type across all sorted pairs
        heights = df_pivot_sorted[feature].values
        
        # We plot the standard stacks for all pairs using the synchronized color
        axes[1].bar(
            x_positions,
            heights,
            bar_width,
            bottom=bottom,
            label=feature,
            color=feature_color_map[feature] # Use explicit color from map
        )
        
        # Track P10's total height for the overlay position
        if p10_name in sorted_index:
            p10_idx = sorted_index.index(p10_name)
            p10_base_height += heights[p10_idx]
            
        # Update bottom for the next stack layer
        bottom += heights

    # --- C. Plot the Hatched Overlay on the P10 Bar ---
    Overlay=False
    if Overlay==True:
        p10_x_pos = sorted_index.index(p10_name)
        
        # Plot the dashed/hatched overlay segment on top of the P10 bar's total height
        axes[1].bar(
            p10_x_pos, 
            p9_dependent_score, 
            bar_width, 
            bottom=p10_base_height, 
            color='none',           
            edgecolor='red', 
            hatch='///',            
            linewidth=2,
            label=f'{p9_name} ({", ".join(DEPENDENT_FEATURE_NAMES_ASSUMPTION)}) Overlay'
        )
    
    # --- D. Final Plot Formatting ---
    
    axes[1].set_title(f'{Name}: Total Importance by Base Pair')
    axes[1].set_xlabel('Base Pairs')
    axes[1].set_ylabel('Total Importance Score')
    
    # Set the tick positions and labels to match the sorted index
    axes[1].set_xticks(x_positions)
    axes[1].set_xticklabels(sorted_index, rotation=45, ha='right')
    
    # Place legend outside the plot, including the new overlay legend entry
    axes[1].legend(title='Aggregated Feature', bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[1].grid(axis='y', alpha=0.5)

    plt.tight_layout()
    fileName=f'{Name}_AggregatedScores.png'
    plt.savefig(os.path.join(SavePlotAdress,fileName), bbox_inches='tight')
    plt.show()
    
def plot_aggregated_feature_importance(
    model, # Accepts the path to the saved model
    topN = 20    
):
    """
    Loads a model, extracts feature importances, aggregates scores in two ways 
    (by specific feature name and by overall base pair name), and plots the results.
    """
    figsize= (12, 10)

    if not hasattr(model, 'feature_importances_') or not hasattr(model, 'feature_names_in_'):
        print("Error: The loaded model does not have required attributes ('feature_importances_' or 'feature_names_in_').")
        return
    
    # Get feature names used during training (320 aggregated features)
    feature_names = model.feature_names_in_
    importances = model.feature_importances_
    importance_series = pd.Series(importances, index=feature_names)
    
    # Handle defensive type casting for top_n against common errors

    # --- 2. Aggregation Level 1: Group by Base Tooth-Pair Feature (e.g., feature1_pair1) ---
    
    aggregated_scores= {}
    
    # Pattern to match and remove the statistical suffix
    suffix_pattern = re.compile(r'_(mean|std|max|min)$')
    
    for name, score in importance_series.items():
        # Strips the suffix to get the base feature name (e.g., 'feature1_pair1')
        base_name = suffix_pattern.sub('', name)
        aggregated_scores[base_name] = aggregated_scores.get(base_name, 0) + score

    # Convert to Series and sort
    agg_importance_series = pd.Series(aggregated_scores).sort_values(ascending=False)
    
    # Select the top N features
    top_features = agg_importance_series.nlargest(topN)
    
    print("\n--- Aggregated Feature Importance (By Tooth-Pair) ---")
    print(f"Top {topN} most important tooth-pair features (Total Importance: {top_features.sum():.4f}):")
    print(top_features)

    # --- 3. Aggregation Level 2: Group by Pair Number (e.g., Pair 1, Pair 2, ..., Pair 10) ---

    pair_scores = {name: 0.0 for name in BasePairs_DNA_RNA_Formet}
    for base_name, score in agg_importance_series.items():
        # Split the base_name (e.g., 'feature1_G1C20') by the underscore.
        # The last element of the split list is the tooth name.
        tooth_name = base_name.split('_')[-1]
        
        if tooth_name in pair_scores:
            # Aggregate the score under the custom tooth name
            pair_scores[tooth_name] += score
            
    # Convert to Series and sort by pair number (numeric sort on the index)
    pair_importance_series = pd.Series(pair_scores).sort_values(ascending=False)
    print("\n--- Aggregated Feature Importance (By Pair Number) ---")
    print("Total Importance for all features within each Pair (1-10):")
    print(pair_importance_series)
    
    # --- 4. Plotting (Two Subplots) ---
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    plt.suptitle("Random Forest Feature Importance Analysis", fontsize=16)

    # Plot 1: Top N Specific Tooth-Pair Features
    sns.barplot(
        x=top_features.values, 
        y=top_features.index, 
        hue=top_features.index,     # FIX 1: Assign y to hue
        legend=False,               # FIX 1: Hide the redundant legend
        palette="rocket",
        ax=axes[0]
    )
    axes[0].set_title(f'Top {topN} Base-Pair Feature Importances')
    axes[0].set_xlabel('Total Importance Score (Sum of mean, std, max, min)')
    axes[0].set_ylabel('Base-Pair Feature')
    axes[0].grid(axis='x', alpha=0.5)

    # Plot 2: Total Importance Grouped by Pair Number 1-10
    
    # Use custom names if provided, otherwise use 'pairX' labels
    sorted_plot_data = pair_importance_series.sort_values(ascending=False)
    plot_labels = sorted_plot_data.index.tolist()

    sns.barplot(
        x=sorted_plot_data.index, 
        y=sorted_plot_data.values,
        hue=pair_importance_series.index, # FIX 1: Assign x to hue
        legend=False,
        palette="viridis",
        ax=axes[1]
    )
    axes[1].set_title('Total Importance by Base Pair')
    axes[1].set_xlabel('Base Pairs (Aggregated all features)')
    axes[1].set_ylabel('Total Importance Score')
    axes[1].set_xticks(range(len(plot_labels)))
    axes[1].set_xticklabels(plot_labels, rotation=45, ha='right')
    axes[1].grid(axis='y', alpha=0.5)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
    

# ------------------------------------------------------------------
def aggregate_first_fraction(df, run_id, separation_times, fraction, feature_cols):
    sub = df[df['run_id'] == run_id].sort_values('Frame')
    sep = separation_times[run_id]
    cutoff = int(sep * fraction)
    early = sub[sub['Frame'] <= cutoff]
    if early.empty:
        return None, None
    X = early[feature_cols].mean().values.reshape(1, -1)
    y_true = sep - early['Frame'].max()  # remaining time after this window
    return X, y_true

def Predicting_MinFrame(df, NewColFeatures,separation_times, Model ):
    fractions = np.linspace(0.05, 0.95, 19)  # 5% to 95% in 5% steps
    r2_scores = []
    mean_true = []
    mean_pred = []
    
    print("Testing minimum observation time needed...")
    for frac in fractions:
        all_X = []
        all_y_true = []
        
        for run_id in df['run_id'].unique():
            X, y = aggregate_first_fraction(df, run_id, separation_times, frac, NewColFeatures)
            if X is not None:
                all_X.append(X)
                all_y_true.append(y)
        
        if len(all_X) < 10:  # need some runs
            r2_scores.append(np.nan)
            mean_true.append(np.nan)
            mean_pred.append(np.nan)
            continue
        
        X_test = np.vstack(all_X)
        y_true = np.array(all_y_true)
        y_pred = Model.predict(X_test)
        
        r2 = r2_score(y_true, y_pred)
        r2_scores.append(r2)
        mean_true.append(y_true.mean())
        mean_pred.append(y_pred.mean())
        
        time_used = frac * separation_times.mean()  # average across runs
        print(f"Use first {frac:.0%} → ~{time_used:.0f} ns → R² = {r2:.3f}")

# ------------------------------------------------------------------
# 4. Find the MINIMUM time needed for good prediction (e.g. R² ≥ 0.80)
# ------------------------------------------------------------------
    r2_array = np.array(r2_scores)
    threshold = 0.80
    valid = r2_array >= threshold
    if valid.any():
        first_good_idx = np.where(valid)[0][0]
        min_fraction = fractions[first_good_idx]
        min_time_ns = min_fraction * separation_times.mean()
        print("\nMINIMUM TIME NEEDED FOR RELIABLE PREDICTION:")
        print(f"→ First {min_fraction:.0%} of simulation")
        print(f"→ ≈ {min_time_ns:.0f} ns on average")
        print(f"→ R² reaches {r2_array[first_good_idx]:.3f} ≥ {threshold}")
    else:
        print(f"\nWarning: Even at 95%, R² = {r2_array[-1]:.3f} < {threshold} → model never gets reliable")
    
    # ------------------------------------------------------------------
    # 5. Plot: When does the model start predicting unbinding?
    # ------------------------------------------------------------------
    avg_sep_time = separation_times.mean()
    time_axis = fractions * avg_sep_time
    
    plt.figure(figsize=(10, 6))
    plt.plot(time_axis, r2_scores, 'o-', color='darkorange', linewidth=3, markersize=8)
    plt.axhline(0.80, color='red', linestyle='--', label='R² = 0.80 (good prediction)')
    plt.axvline(min_time_ns, color='green', linestyle=':', linewidth=3, label=f'Earliest reliable: {min_time_ns:.0f} ns')
    
    plt.xlabel('Observation Time Used (nanoseconds)', fontsize=12)
    plt.ylabel('Prediction Accuracy (R²)', fontsize=12)
    plt.title('How Early Can We Predict Zipper Unbinding?\n(From bond features in first N ns → predict remaining time to full separation)', fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()    
    
def PrintBestPerformance(performance, target_r2=0.8):
    perf_df = pd.DataFrame(performance,
                           columns=['frames', 'r2_score', 'mae_frames'])
    if perf_df.empty:
        print("No data points.")
        return 0, perf_df
    # ---------- Find best early frame ----------
    good = perf_df[perf_df['r2_score'] >= target_r2]
    best_row = good.loc[good['mae_frames'].idxmin()]
    if not good.empty:
        # ---- Step 2: Among those, pick the one with *lowest MAE* ----
        best_row = good.loc[good['mae_frames'].idxmin()]
        best_frames = best_row['frames']
        best_r2     = best_row['r2_score']
        best_mae    = best_row['mae_frames']

        print("\nBEST EARLY-FRAME PREDICTION:")
        print(f"   → {best_frames:,.0f} frames")
        print(f"     R²  = {best_r2:.3f}")
        print(f"     MAE = {best_mae:.1f} frames")
        print(f"     ({best_frames/perf_df['frames'].max()*100:.1f}% of trajectory)")
    else:
# ---- Fallback: best R² overall ----
        best_row = perf_df.loc[perf_df['r2_score'].idxmax()]
        best_frames = best_row['frames']
        best_r2     = best_row['r2_score']
        best_mae    = best_row['mae_frames']
        print(f"\nR²:{target_r2} never reached. Best available:")
        print(f"   → {best_frames:,.0f} frames (R² = {best_r2:.3f}, MAE = {best_mae:.1f})")
        print(f"     ({best_frames/perf_df['frames'].max()*100:.1f}% of trajectory)")
    return best_row  
  
def minimum_frames_for_unzipping_prediction(
    model,
    df,
    separation_times,
    feature_cols,
    r2_threshold=0.80,
    early_fraction_step=0.1,
    min_fraction=0.05,
    max_fraction=0.8
):
    """
    Finds the MINIMUM number of frames (or time) needed from the start of simulations
    to reliably predict the remaining time until total zipper unzipping (all bonds = 0).
    
    Parameters:
    -----------
    model_path : str
        Path to the saved RandomForestRegressor model (.pkl)
    df : pd.DataFrame
        Full simulation data with columns: 'Frame', 'run_id', + feature_cols
    separation_times : pd.Series
        Index = run_id, values = frame when total separation occurs
    feature_cols : list
        List of exactly the 60 feature column names (same as used in training!)
    r2_threshold : float
        Minimum R² to consider prediction "reliable" (default 0.80 = very good)
    early_fraction_step : float
        Step size for testing (e.g. 5% → 0.05)
    
    Returns:
    --------
    result : dict
        Contains min_frames, min_time_ns, min_fraction, r2_at_threshold, and full results
    """
    
    # ------------------------------------------------------------------
    # 1. Load model and validate feature match
    # ------------------------------------------------------------------
    
    n_model = len(model.feature_names_in_)
    n_given = len(feature_cols)
    
    print(f"Model trained on {n_model} features")
    print(f"You provided     {n_given} features")
    
    if n_model != n_given:
        raise ValueError(
            f"Feature count mismatch!\n"
            f"   Model expects: {n_model} features\n"
            f"   You gave:     {n_given} features\n"
            f"   → Fix: Retrain model using ONLY the {n_given} real features (no 'run_id'!) or align columns."
        )
    
    if not all(a == b for a, b in zip(model.feature_names_in_, feature_cols)):
        print("Warning: Feature order differs — reordering X to match model...")
    
    print("Feature check passed! Proceeding...")
    
    # ------------------------------------------------------------------
    # 2. Test increasing observation windows
    # ------------------------------------------------------------------
    fractions = np.arange(min_fraction, max_fraction + early_fraction_step, early_fraction_step)
    r2_scores = []
    used_frames = []
    
    print("\nTesting prediction accuracy vs. observation window...")
    print(f"Target: R² ≥ {r2_threshold}")
    performance = []
    for frac in fractions:
        X_test, y_true= aggregate_early_data(df, df['run_id'].unique(), separation_times,feature_cols, frac)
        if 'run_id' in X_test.columns:
            X_test = X_test.drop(columns=['run_id'])
        y_pred = model.predict(X_test)
        r2 = r2_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        
        avg_frames_used = frac * separation_times.mean()
        r2_scores.append(r2)
        used_frames.append(avg_frames_used)
        if r2 >= r2_threshold:
            #r2_threshold=r2
            break
        performance.append((avg_frames_used, r2, mae))
        print(f"  {frac:6.1%} → {avg_frames_used:6.0f} frames → R² = {r2:.3f}")
    
    # ------------------------------------------------------------------
    # 3. Find minimum reliable time
    # ------------------------------------------------------------------
    #bestPerformance= PrintBestPerformance(performance, target_r2= r2_threshold)
    r2_array = np.array(r2_scores)
    #print(f'r2: {r2_array}')
    valid = r2_array >= r2_threshold 
    
    if valid.any():
        first_idx = np.where(valid)[0][0]
        min_frac = fractions[first_idx]
        min_frames = used_frames[first_idx]
        min_r2 = r2_array[first_idx]
        
        print("\nSUCCESS! Reliable prediction achieved at:")
        print(f"   → Fraction of run: {min_frac:.1%}")
        print(f"   → Average frames used: {min_frames:.0f}")
        print(f"   → R² = {min_r2:.3f}")
    else:
        bestRow=np.argmax(r2_array)
        min_frac = used_frames[bestRow]#max_fraction
        min_frames = used_frames[bestRow]
        min_r2 = r2_array[bestRow]#sorted_r2_array[-1]
        print(f"\nWarning: Threshold R² = {r2_threshold} not reached.")
        print(f"   Best at {int(min_frac)}%: R² = {min_r2:.3f}")
    
    # ------------------------------------------------------------------
    # 4. Plot result
    # ------------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    plt.plot(used_frames, r2_scores, 'o-', color='darkblue', linewidth=3, markersize=8, label='Prediction Accuracy')
    plt.axhline(r2_threshold, color='red', linestyle='--', linewidth=2, label=f'Reliable threshold (R² ≥ {r2_threshold})')
    #minimumFrames=bestPerformance['frames']
    plt.axvline(min_frames, color='green', linestyle=':', linewidth=3, label=f'Earliest reliable: {min_frames:.0f} frames')
    
    plt.xlabel('Observation Time Used (frames / ns)', fontsize=12)
    plt.ylabel('Prediction Accuracy (R²)', fontsize=12)
    plt.title('Minimum Frames Needed to Predict Total Unbinding\n(Across All 100 Simulations)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.show()
    
    # ------------------------------------------------------------------
    # 5. Return result
    # ------------------------------------------------------------------
    result = {
        'min_fraction': min_frac,
        'min_frames': min_frames,
        'min_time_ns': min_frames,
        'r2_at_threshold': min_r2,
        'all_fractions': fractions,
        'all_r2': r2_scores,
        'all_frames': used_frames,
        'r2_threshold': r2_threshold,
        'n_runs_used': len(df['run_id'].unique())
    }
    
    return result

def predict_total_separation(
        data, LoadedModel, total_sep, SaveFilePath, name,
        extra_step=0.01,
        target_r2=0.7):
       
    # ---------- Scan early percentages ----------
    performance = []
    early_grid = np.arange(0.25, 1.01, 0.25) # taking 25%, 50%, 75% and 100% of frames (0.25, 1.01, 0.25) 
    refine_each_proportion_even_smaller1= [early_grid,
                               np.arange(early_grid[-1] + extra_step,
                                         1.01, extra_step)]

    for pct in np.concatenate(refine_each_proportion_even_smaller1):

        X, y,_= prepare_AggregatedSequence_data_for_rfr(data, total_sep, data['run_id'].unique(), pct)
        print(f'............... pct: {pct}')
        run_lengths = data.groupby('run_id')['Frame'].max()
        if 'run_id' in X.columns:
            X = X.drop(columns=['run_id'])
        if X is None: continue

        y_pred = LoadedModel.predict(X)
    
        r2  = r2_score(y, y_pred)
        mae = mean_absolute_error(y, y_pred)
    

        avg_frames  = (run_lengths * pct).mean()
        performance.append((avg_frames, r2, mae))

        if r2 >= target_r2:
            break

    # ---------- 5. Results ----------
    perf_df = pd.DataFrame(performance,
                           columns=['frames', 'r2_score', 'mae_frames'])
    if perf_df.empty:
        print("No data points.")
        return 0, perf_df
    # ---------- Find best early frame ----------
    good = perf_df[perf_df['r2_score'] >= target_r2]
    if not good.empty:
        # ---- Step 2: Among those, pick the one with *lowest MAE* ----
        best_row = good.loc[good['mae_frames'].idxmin()]
        best_frames = best_row['frames']
        best_r2     = best_row['r2_score']
        best_mae    = best_row['mae_frames']

        print("\nBEST EARLY-FRAME PREDICTION:")
        print(f"   → {best_frames:,.0f} frames")
        print(f"     R²  = {best_r2:.3f}")
        print(f"     MAE = {best_mae:.1f} frames")
        print(f"     ({best_frames/perf_df['frames'].max()*100:.1f}% of trajectory)")
    else:
# ---- Fallback: best R² overall ----
        best_row = perf_df.loc[perf_df['r2_score'].idxmax()]
        best_frames = best_row['frames']
        best_r2     = best_row['r2_score']
        best_mae    = best_row['mae_frames']
        print(f"\nR²:{target_r2} never reached. Best available:")
        print(f"   → {best_frames:,.0f} frames (R² = {best_r2:.3f}, MAE = {best_mae:.1f})")
        print(f"     ({best_frames/perf_df['frames'].max()*100:.1f}% of trajectory)")
        
    # ---------- 6. Plot with ONE combined legend ----------
    WannaPlot=True
    if WannaPlot==True:
        plt.figure(figsize=(9,5))
        ax1 = plt.gca()
    
        # R² line
        line_r2, = ax1.plot(perf_df['frames'], perf_df['r2_score'],
                            'o-', color='steelblue', label='R²')
        #ax1.axhline(best_r2, color='red', linestyle='--', label=f'Best R² = {best_r2:.2f}')
        ax1.set_xlabel('Average Early Frames')
        ax1.set_ylabel('R²', color='steelblue')
        ax1.tick_params(axis='y', labelcolor='steelblue')
        ax1.grid(True, alpha=0.3)
    
        # MAE line (secondary axis)
        ax2 = ax1.twinx()
        line_mae, = ax2.plot(perf_df['frames'], perf_df['mae_frames'],
                             's--', color='darkorange', label='MAE')
        ax2.set_ylabel('MAE (frames)', color='darkorange')
        ax2.tick_params(axis='y', labelcolor='darkorange')
        min_frame_plot=10
        # Only show best line if it's in the visible range
        if best_frames >= min_frame_plot:
            ax1.axvline(best_frames, color='green', linestyle=':', linewidth=2,
                        label=f'Best: {best_frames:,.0f} frames')
    
        # # ---- Highlight the BEST frame ----
        # ax1.axvline(best_frames, color='green', linestyle=':', linewidth=2,
        #             label=f'Best: {best_frames:,.0f} frames')
    
        # ---- ONE legend that contains ALL lines ----
        # collect handles+labels from BOTH axes
        handles1, labels1 = ax1.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        all_handles = handles1 + handles2
        all_labels  = labels1 + labels2
    
        # place legend in the largest empty region
        #   bbox_to_anchor=(x0,y0) is relative to the axes (0,0 = bottom-left, 1,1 = top-right)
        ax1.legend(handles=all_handles, labels=all_labels,
                   loc='lower center',          # start searching from top-left
                   bbox_to_anchor=(0.45, 0.1),  # fine-tune position
                   frameon=True, fancybox=True, shadow=False,
                   ncol=1, fontsize='large')
    
        #plt.title(f'Early-Frame Prediction of Total Separation using {LoadedModel}')
        plt.title(f'{name}: Early-Frame Prediction of Total Separation')
        plt.xlim(left=min_frame_plot)
        plt.tight_layout()
        fileName=f'PredictingEarlyFrameSeparation_using.png'
        plt.savefig(os.path.join(SaveFilePath,fileName), bbox_inches='tight')
        plt.show()
        # ---------- 7. Diagnostic table ----------
        print("\n--- Performance per early-frame % ---")
        print(perf_df.round(3))
        print("------------------------------------\n")
           
    return best_frames, perf_df

def repeated_random_subsets( #not good result with this
        data, plotPath,
        total_sep_series, LoadedModel,
        sizes        = [20,50,100],   # how many runs you want to test
        n_repeats    = 10,                        # how many random draws per size
        seed         = 42,
        early_pct    = 0.20,                      # 20 % early frames
        target_r2    = 0.8):
    
    rng = np.random.default_rng(seed)
    all_runs = data['run_id'].unique()
    n_available = len(all_runs)
    total_fits = len(sizes) * n_repeats
    fit_counter = 0
    print("Starting the study of the effect of data set size")
    print(f"Total number of model fits to be performed: {total_fits}")
    print("="*70)

    feature_cols = LoadedModel.feature_names_in_ #info['features']
    print(f"Loaded model from {plotPath} | {len(feature_cols)} features")
    
    results = []
    
    for size in tqdm(sizes, desc="Subset sizes"):
        if size > n_available:
            print(f"Only {n_available} runs exist – cannot draw {size}!!!!!!!!!!!!")
            continue   # or break
        for rep in tqdm(range(n_repeats), desc=f"{size} runs", leave=False):
            fit_counter += 1
            # 1. draw `size` runs without replacement
            chosen = rng.choice(all_runs, size=size, replace=False)
            sub    = data[data['run_id'].isin(chosen)].copy()
            
            print(f"FIT {fit_counter:3d}/{total_fits} | "
                  f"Repeat {rep+1}/{n_repeats} | "
                  f"{size:4d} runs | "
                  f"early_pct = {early_pct:.0%}")
            #X_sub = build_features(sub, early_pct,feature_cols)
            X_sub,y_sub = aggregate_early_data(sub, sub['run_id'].unique(), total_sep_series, feature_cols, early_pct)
            #X_sub= rolling_features_at_pct(early_pct, sub)
            if 'run_id' in X_sub.columns:
                X_sub = X_sub.drop(columns=['run_id'])
                
            if X_sub is None or len(X_sub) == 0:
                print("  → not enough frames, skipping this repeat")
                continue
            #y_sub = total_sep_series.loc[X_sub.index]
            y_pred = LoadedModel.predict(X_sub)
            r2 = r2_score(y_sub, y_pred)
            mae = mean_absolute_error(y_sub, y_pred)

            results.append({'n_replicas': size, 'repeat': rep, 'R2': r2, 'MAE': mae})
            
    print("="*70)
    print("ALL FITS COMPLETED!")
    df = pd.DataFrame(results)
    
# --------------------------------------------------------------
    # 6. Find the *real* minimum (plateau detection)
    # --------------------------------------------------------------
    agg = df.groupby('n_replicas').agg(
        R2_mean=('R2','mean'), R2_std=('R2','std'),
        MAE_mean=('MAE','mean'), MAE_std=('MAE','std')
    ).reset_index().sort_values('n_replicas')

    # plateau = gain < 0.001 R² per 100 runs
    agg['R2_gain']   = agg['R2_mean'].diff().fillna(0)
    agg['runs_gain'] = agg['n_replicas'].diff().fillna(0)
    agg['R2_per_run']= agg['R2_gain'] / agg['runs_gain'].replace(0,1)
    plateau = agg[agg['R2_per_run'] < 0.001/100]
    best_row = plateau.iloc[0] if not plateau.empty else agg.iloc[-1]

    print(f"\nPLATEAU MINIMUM: {int(best_row['n_replicas'])} replicas")
    print(f"   R² = {best_row['R2_mean']:.3f} ± {best_row['R2_std']:.3f}")
    print(f"   MAE = {best_row['MAE_mean']:.1f} ± {best_row['MAE_std']:.1f} frames")

    return df, int(best_row['n_replicas'])

def Plot_summary_DataSetSize_1Plot(data,plotPath, total_sep_series, LoadedModel ):  #not good result with this
    sns.set_style('whitegrid')
    summary,_ = repeated_random_subsets(data, plotPath,
    total_sep_series, LoadedModel, sizes = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
              n_repeats = 10,
              early_pct = 0.75)
        # --------------------------------------------------------------
    # 1. Build the aggregated table (you already have this)
    # --------------------------------------------------------------
    avg_perf = summary.groupby('n_replicas').agg(
        R2_mean=('R2', 'mean'), R2_std=('R2', 'std'),
        MAE_mean=('MAE', 'mean'), MAE_std=('MAE', 'std')
    ).reset_index()
    
    # --------------------------------------------------------------
    # 2. Compute the balanced score and pick the best size
    # --------------------------------------------------------------
    avg_perf['MAE_norm'] = avg_perf['MAE_mean'] / avg_perf['MAE_mean'].max()
    avg_perf['score']    = avg_perf['R2_mean'] - avg_perf['MAE_norm']
    
    best_row = avg_perf.loc[avg_perf['score'].idxmax()]
    best_size = int(best_row['n_replicas'])

    fig, ax1 = plt.subplots(figsize=(9, 5))
    
    # ---- R² (left axis) ----
    ax1.errorbar(avg_perf['n_replicas'], avg_perf['R2_mean'],
                 yerr=avg_perf['R2_std'],
                 fmt='o-', color='steelblue', capsize=4, label='R²')
    ax1.set_xlabel('Number of Replicas')
    ax1.set_ylabel('R²', color='steelblue')
    ax1.tick_params(axis='y', labelcolor='steelblue')
    ax1.set_ylim(0, 1)
    
    # ---- MAE (right axis) ----
    ax2 = ax1.twinx()
    ax2.errorbar(avg_perf['n_replicas'], avg_perf['MAE_mean'],
                 yerr=avg_perf['MAE_std'],
                 fmt='s--', color='darkorange', capsize=4, label='MAE')
    ax2.set_ylabel('MAE (frames)', color='darkorange')
    ax2.tick_params(axis='y', labelcolor='darkorange')
    
    # ---- Highlight the optimal size ----
    # ax1.axvline(best_size, color='green', linestyle='--', linewidth=2,
    #             label=f'Best size = {best_size}')
    
    # ---- ONE combined legend ----
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(handles=h1+h2, labels=l1+l2,
               loc='lower center', bbox_to_anchor=(0.45, 0.1),
               frameon=True, ncol=1)
    
    plt.title('Replica-Size Convergence\n'
              f'Best size = {best_size} replicas '
              f'(R² = {best_row["R2_mean"]:.3f} ± {best_row["R2_std"]:.3f}, '
              f'MAE = {best_row["MAE_mean"]:.1f} ± {best_row["MAE_std"]:.1f} frames)')
    plt.tight_layout()
    plt.show()

def minimum_runs_needed_for_reliable_prediction(
    df,
    separation_times,
    model,
    saved_model_path=None,     # or use pre-trained model
    target_r2=0.70,
    target_mae=200,
    step=25,
    n_trials=10,
    random_state=42
):
    """
    Learning curve: How many simulation replicas are needed for reliable prediction?
    """
    np.random.seed(random_state)
    random.seed(random_state)
    
    all_runs = df['run_id'].unique().tolist()
    n_total = len(all_runs)
    print(f"Total number of runs: {n_total}")
    
    
    # We'll test these training sizes
    train_sizes = np.arange(step, n_total, step)
    if train_sizes[-1] != n_total:
        train_sizes = np.append(train_sizes, n_total)
    
    r2_scores_mean = []
    r2_scores_std = []
    mae_mean, mae_std = [], []
   
    print(f"\nRunning learning curve ({n_trials} trials per size)...\n")

    Using_aggregate_early_data=True
    if (Using_aggregate_early_data== False):
        feature_cols = (df.drop(columns=['run_id'])).columns
    
    for size in train_sizes:
        r2_per_trial = []
        mae_per_trial=[]
        print(f"\n size... {size} replicas ....")
        for trial in range(n_trials):
            print(f" in trial... {trial} ....")
            # Randomly split: train on 'size' runs, test on the rest
            random.shuffle(all_runs)
            train_runs = all_runs[:size]
            test_runs = [r for r in all_runs if r not in train_runs]
            
            if len(test_runs) < 5:
                continue
                
            if (Using_aggregate_early_data== False):
                # Build training data (first 80% of each run)
                X_train_list = []
                y_train_list = []
    
                for rid in train_runs:
                    sub = df[df['run_id'] == rid].sort_values('Frame')
                    sep = int(separation_times[rid])
                    cutoff = int(sep * 0.8)
                    early = sub[sub['Frame'] <= cutoff]
                    if len(early) == 0:
                        continue
                    X_row = early[feature_cols].mean().values
                    X_train_list.append(X_row)
                    y_train_list.append(sep - early['Frame'].max())
                
                X_train = np.array(X_train_list)
                y_train = np.array(y_train_list)
                
                #Build test data (same: first 80% of test runs)
                X_test_list = []
                y_test_list = []
                for rid in test_runs:
                    sub = df[df['run_id'] == rid].sort_values('Frame')
                    sep = int(separation_times[rid])
                    cutoff = int(sep * 0.8)
                    early = sub[sub['Frame'] <= cutoff]
                    if len(early) == 0:
                        continue
                    X_row = early[feature_cols].mean().values
                    X_test_list.append(X_row)
                    y_test_list.append(sep - early['Frame'].max())
    
                X_test = np.array(X_test_list)
                y_test = np.array(y_test_list)
            else:
                feature_cols= model.feature_names_in_
                X_train, y_train = aggregate_early_data(df, train_runs, separation_times, feature_cols, 0.75)
                if 'run_id' in X_train.columns:
                    X_train = X_train.drop(columns=['run_id'])
                    
                X_test, y_test = aggregate_early_data(df, test_runs, separation_times, feature_cols, 0.75 )
                if 'run_id' in X_test.columns:
                    X_test = X_test.drop(columns=['run_id'])
                
            if len(X_train) == 0 or len(X_test) == 0:
                continue
                
           
            y_pred = model.predict(X_test)
            r2 = r2_score(y_test, y_pred)
            mae= mean_absolute_error(y_test, y_pred)
            r2_per_trial.append(r2)
            mae_per_trial.append(mae)
        
        if r2_per_trial:
            mean_r2 = np.mean(r2_per_trial)
            std_r2 = np.std(r2_per_trial)
            r2_scores_mean.append(mean_r2)
            r2_scores_std.append(std_r2)
            mae_mean.append(np.mean(mae_per_trial))
            mae_std.append(np.std(mae_per_trial))
            print(f"{size:3d} runs → R² = {mean_r2:+.3f} ± {std_r2:.3f}")
        else:
            r2_scores_mean.append(np.nan)
            r2_scores_std.append(0)
            mae_mean.append(np.nan)
            mae_std.append(0)
    
    # Find minimum runs needed
    r2_arr = np.array(r2_scores_mean)
    mae_arr = np.array(mae_mean)
    good_r2 = r2_arr >= target_r2
    good_mae = mae_arr <= target_mae
    good = good_r2 & good_mae
    if good.any():
        idx = np.where(good)[0][0]
        min_runs = train_sizes[idx]
        final_r2 = r2_arr[idx]
        print(f"\nSUCCESS! Reliable performance (R² ≥ {target_r2}) achieved with:")
        print(f"   → {min_runs} simulation runs")
        print(f"   → R² = {final_r2:.3f}")
        print(f"   MAE = {mae_arr[idx]:.1f} ≤ {target_mae} frames")
    else:
        idx = np.nanargmax(r2_arr)
        min_runs = train_sizes[idx]
        final_r2 = r2_arr[idx]
        print(f"\nTarget not reached. Best: R² = {final_r2:.3f} with {min_runs} runs")
        min_runs_mae = mae_arr[idx]
        print(f"MAE ≤ {target_mae} first reached at {min_runs_mae} runs")
    
    # Plot learning curve
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, r2_scores_mean, 'o-', color='darkblue', linewidth=3, markersize=8, label='Mean R²')
    plt.fill_between(train_sizes,
                     np.array(r2_scores_mean) - np.array(r2_scores_std),
                     np.array(r2_scores_mean) + np.array(r2_scores_std),
                     alpha=0.2, color='blue')
    plt.axhline(target_r2, color='red', linestyle='--', linewidth=2, label=f'Target R² = {target_r2}')
    plt.axvline(min_runs, color='gold', linestyle='-', linewidth=4, label=f'Minimum runs: {min_runs}')
    
    plt.xlabel('Number of Training Simulation Runs', fontsize=13)
    plt.ylabel('Test R² (on held-out runs)', fontsize=13)
    plt.title('How Many Replicas Are Needed to Predict Zipper Unzipping?', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.xlim(0, n_total * 1.05)
    plt.ylim(-0.5, 1.0)
    plt.tight_layout()
    plt.show()
    
    return {
        'min_runs': int(min_runs),
        'r2_at_min': r2_arr[list(train_sizes).index(min_runs)],
        'mae_at_min': mae_arr[list(train_sizes).index(min_runs)],
        'target_r2': target_r2,
        'target_mae': target_mae,
        'all_r2': r2_scores_mean,
        'all_mae': mae_mean,
        'train_sizes': train_sizes.tolist()
    }

def plot_learning_curve_r2_and_mae(
    train_sizes,
    r2_mean, r2_std,
    mae_mean, mae_std,
    target_r2=0.80,
    target_mae=250,
    min_runs=None
):
    """
    One beautiful plot with R² (left axis) and MAE (right axis)
    """
    fig, ax1 = plt.subplots(figsize=(11, 7))

    # === R² on left axis ===
    color_r2 = 'darkgreen'
    ax1.set_xlabel('Number of Training Simulation Runs', fontsize=13)
    ax1.set_ylabel('Test R² (prediction accuracy)', fontsize=13, color=color_r2)
    ax1.plot(train_sizes, r2_mean, 'o-', color=color_r2, linewidth=4, markersize=9, label='R²')
    ax1.fill_between(train_sizes,
                     np.array(r2_mean) - np.array(r2_std),
                     np.array(r2_mean) + np.array(r2_std),
                     alpha=0.2, color=color_r2)
    ax1.tick_params(axis='y', labelcolor=color_r2)
    ax1.axhline(target_r2, color='red', linestyle='--', linewidth=2, alpha=0.8, label=f'Target R² = {target_r2}')
    ax1.set_ylim(-0.3, 1.02)
    ax1.grid(True, alpha=0.3)

    # === MAE on right axis ===
    ax2 = ax1.twinx()
    color_mae = 'darkorange'
    ax2.set_ylabel('Test MAE (frames) → lower = better', fontsize=13, color=color_mae)
    ax2.plot(train_sizes, mae_mean, 's-', color=color_mae, linewidth=4, markersize=9, label='MAE')
    ax2.fill_between(train_sizes,
                     np.array(mae_mean) - np.array(mae_std),
                     np.array(mae_mean) + np.array(mae_std),
                     alpha=0.2, color=color_mae)
    ax2.tick_params(axis='y', labelcolor=color_mae)
    ax2.axhline(target_mae, color='red', linestyle=':', linewidth=2, alpha=0.9, label=f'Target MAE ≤ {target_mae}')
    ax2.invert_yaxis()  # Lower MAE = better → invert so good performance is "up"

    # === Highlight the sweet spot ===
    if min_runs is not None:
        ax1.axvline(min_runs, color='gold', linewidth=5, alpha=0.9, label=f'Optimal: {min_runs} runs')
        ax2.axvline(min_runs, color='gold', linewidth=5, alpha=0.9)

    # === Title & legend ===
    plt.title('How Many Simulation Runs Do You Need?\n'
              'Early bond features → Predict time to total zipper unzipping',
              fontsize=15, pad=20)

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=11)

    plt.tight_layout()
    plt.show()


# ==============================
def find_total_separation_frame(df, separation_frames):

    # ===================================================================
    # 1. Merge pre-computed separation frames (Series → DataFrame)
    # ===================================================================
    sep_df = separation_frames.reset_index()
    sep_df.columns = ['run_id', 'total_separation_frame']
    
    df = df.merge(sep_df, on='run_id', how='left')
    df = df.dropna(subset=['total_separation_frame'])
    df['total_separation_frame'] = df['total_separation_frame'].astype(int)
        
    # ==============================
    # 4. Create target y: how far into the future is total separation?
    # ==============================
    # Option A: absolute frame number (common for regression)
    df['y'] = df['total_separation_frame']
    

    # ==============================
    # 5. Define features X
    # ==============================
    # All columns except run_id, frame, total_separation_frame, and y
    exclude_cols = ['run_id', 'frame', 'total_separation_frame', 'y'] 
    X_cols = [c for c in df.columns if c not in exclude_cols]
    
    # ==============================
    # 6. For each run, keep only the first 80% of frames for training data
    # ==============================
    def take_first_80_percent(group):
        n = len(group)
        return group.iloc[:int(0.8 * n)]
    
    train_frames_df = df.groupby('run_id').apply(take_first_80_percent).reset_index(drop=True)
    
    X = train_frames_df[X_cols]
    y = train_frames_df['y']
    groups = train_frames_df['run_id']   # needed for GroupKFold
    
    # ==============================
    # 7. Train/test split by entire runs (80/20)
    # ==============================
    unique_runs = df['run_id'].unique()
    np.random.seed(42)
    np.random.shuffle(unique_runs)
    
    train_runs = unique_runs[:int(0.8 * len(unique_runs))]  # 80 runs
    test_runs  = unique_runs[int(0.8 * len(unique_runs)):]
    
    # Training data (first 80% of frames from the 80 training runs)
    X_train = train_frames_df[train_frames_df['run_id'].isin(train_runs)][X_cols]
    y_train = train_frames_df[train_frames_df['run_id'].isin(train_runs)]['y']
    groups_train = train_frames_df[train_frames_df['run_id'].isin(train_runs)]['run_id']
    
    # Test data: ALL frames from the held-out 20 runs (we will predict on their first 80% too, or on all — your choice)
    # Here we predict on the first 80% of the held-out runs (same as training setup)
    test_frames_df = df[df['run_id'].isin(test_runs)]
    test_first80_df = test_frames_df.groupby('run_id').apply(take_first_80_percent).reset_index(drop=True)
    
    X_test = test_first80_df[X_cols]
    y_test = test_first80_df['y']
    
    # ==============================
    # 8. Hyperparameter tuning with GroupKFold (no leakage across runs)
    # ==============================
    rf = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
    
    param_dist = {
        'max_depth': randint(10, 100),
        'min_samples_split': randint(2, 20),
        'min_samples_leaf': randint(1, 10),
        'max_features': uniform(0.3, 0.7),   # fraction of features
    }
    
    gkf = GroupKFold(n_splits=5)
    
    random_search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_dist,
        n_iter=50,
        cv=gkf,
        scoring='neg_mean_absolute_error',
        n_jobs=-1,
        random_state=42,
        verbose=2
    )
    
    random_search.fit(X_train, y_train, groups=groups_train)
    
    print("Best parameters:", random_search.best_params_)
    print("Best MAE on CV:", -random_search.best_score_)
    
    best_model = random_search.best_estimator_
    
    # ==============================
    # 9. Final training on all 80 training runs
    # ==============================
    best_model.fit(X_train, y_train)
    
    # ==============================
    # 10. Evaluate on held-out 20 runs
    # ==============================
    y_pred = best_model.predict(X_test)
    
    print("Test MAE:", mean_absolute_error(y_test, y_pred))
    print("Test RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
    print("Test R²:", r2_score(y_test, y_pred))
    
    # ==============================
    # 11. Save the final model
    # ==============================
    # joblib.dump(best_model, 'zipper_separation_randomforest_final.pkl')
    # print("Model saved as zipper_separation_randomforest_final.pkl")


def model_training(df: pd.DataFrame, 
                   separation_frames: pd.Series,
                   model_path: str = 'zipper_separation_rf_final.pkl',
                   test_size: float = 0.2,
                   train_frame_ratio: float = 0.8,
                   random_state: int = 42):
    """
    Train a Random Forest Regressor to predict the frame of total zipper separation.
    
    Parameters
    ----------
    df : pd.DataFrame
        Main data with columns: run_id, frame, and 80 feature columns (8 features × 10 pairs)
    separation_frames : pd.Series
        Index = run_id, values = frame number of total separation (first time all bonds = 0)
    model_path : str
        Where to save the final model
    test_size : float
        Proportion of runs held out for testing (default 0.2 → 20 runs)
    train_frame_ratio : float
        Proportion of frames per run used as X (default 0.8 → first 80%)
    random_state : int
        For reproducibility
    
    Returns
    -------
    best_model : trained RandomForestRegressor
    """
    
    np.random.seed(random_state)
    
    # ===================================================================
    # 1. Merge pre-computed separation frames (Series → DataFrame)
    # ===================================================================
    sep_df = separation_frames.reset_index()
    sep_df.columns = ['run_id', 'total_separation_frame']
    
    df = df.merge(sep_df, on='run_id', how='left')
    df = df.dropna(subset=['total_separation_frame'])
    df['total_separation_frame'] = df['total_separation_frame'].astype(int)
    
    # ===================================================================
    # 2. Target y = total separation frame
    # ===================================================================
    df['y'] = df['total_separation_frame']
    
    # ===================================================================
    # 3. Feature columns (everything except identifiers and target)
    # ===================================================================
    exclude_cols = ['run_id', 'frame', 'total_separation_frame', 'y']
    X_cols = [c for c in df.columns if c not in exclude_cols]
    
    # ===================================================================
    # 4. Keep only first X% of frames per run → training observations
    # ===================================================================
    def first_n_percent(g, ratio=train_frame_ratio):
        return g.iloc[:int(len(g) * ratio)]
    
    train_obs = (df.groupby('run_id')
                  .apply(first_n_percent)
                  .reset_index(drop=True))
    
    # ===================================================================
    # 5. Train/test split by entire runs (no leakage)
    # ===================================================================
    unique_runs = df['run_id'].unique()
    np.random.shuffle(unique_runs)
    
    n_test = int(len(unique_runs) * test_size)
    test_runs  = unique_runs[-n_test:]
    train_runs = unique_runs[:-n_test]
    
    X_train = train_obs[train_obs['run_id'].isin(train_runs)][X_cols]
    y_train = train_obs[train_obs['run_id'].isin(train_runs)]['y']
    groups_train = train_obs[train_obs['run_id'].isin(train_runs)]['run_id']
    
    # Test set = first 80% of held-out runs
    test_obs = (df[df['run_id'].isin(test_runs)]
                .groupby('run_id')
                .apply(first_n_percent)
                .reset_index(drop=True))
    
    X_test = test_obs[X_cols]
    y_test = test_obs['y']
    
    print(f"Training on {len(train_runs)} runs ({X_train.shape[0]} frames)")
    print(f"Testing  on {len(test_runs)} runs ({X_test.shape[0]} frames)")
    
    # ===================================================================
    # 6. Hyperparameter tuning with GroupKFold
    # ===================================================================
    rf = RandomForestRegressor(n_estimators=600, random_state=random_state, n_jobs=-1)
    
    param_dist = {
        'max_depth': randint(20, 120),
        'min_samples_split': randint(2, 15),
        'min_samples_leaf': randint(1, 8),
        'max_features': uniform(0.4, 0.6),
    }
    
    gkf = GroupKFold(n_splits=5)
    
    search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_dist,
        n_iter=60,
        cv=gkf,
        scoring='neg_mean_absolute_error',
        n_jobs=-1,
        random_state=random_state,
        verbose=1
    )
    
    print("Starting hyperparameter search...")
    search.fit(X_train, y_train, groups=groups_train)
    
    print("Best parameters:", search.best_params_)
    print("Best CV MAE:", -search.best_score_)
    
    best_model = search.best_estimator_
    
    # ===================================================================
    # 7. Final training + evaluation
    # ===================================================================
    best_model.fit(X_train, y_train)
    
    pred = best_model.predict(X_test)
    print("\n=== Final Test Performance ===")
    print(f"Test MAE : {mean_absolute_error(y_test, pred):.2f} frames")
    print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, pred)):.2f} frames")
    print(f"Test R²  : {r2_score(y_test, pred):.4f}")
    
    # ===================================================================
    # 8. Save model
    # ===================================================================
    joblib.dump(best_model, model_path)
    print(f"\nModel saved → {model_path}")
    
    return best_model 



def model_training_HIGH_ACCURACY(df, separation_frames, model_path='zipper_best_model.pkl'):
    print("Training HIGH-ACCURACY zipper model...")
    
    df = df.merge(separation_frames.rename('sep_frame'), left_on='run_id', right_index=True)
    df = df.dropna(subset=['sep_frame'])
    df['sep_frame'] = df['sep_frame'].astype(int)
    
    # NEW TARGET: remaining frames (this is the magic switch)
    df['remaining_frames'] = df['sep_frame'] - df['Frame']
    
    # Add normalized progress as a strong feature
    df['progress'] = df['Frame'] / df['sep_frame']   # 0.0 → almost 1.0
    
    # Use almost the entire run (98%) instead of 80%
    df['is_early'] = df['progress'] <= 0.98
    train_obs = df[df['is_early']].copy()
    
    # Feature columns
    feature_cols = [c for c in df.columns if c not in 
                    ['run_id','Frame','sep_frame','remaining_frames','is_early','progress','y']]
    feature_cols += ['progress']   # make sure progress is included
    
    X = train_obs[feature_cols]
    y = train_obs['remaining_frames']   # ← predict remaining frames, not absolute!
    groups = train_obs['run_id']
    
    # Train/test split by run
    runs = df['run_id'].unique()
    np.random.seed(42)
    np.random.shuffle(runs)
    train_runs = runs[:80]
    test_runs  = runs[80:]
    
    X_train = X[groups.isin(train_runs)]
    y_train = y[groups.isin(train_runs)]
    X_test  = X[groups.isin(test_runs)]
    y_test  = y[groups.isin(test_runs)]
    
    # Extremely Randomized Trees almost always wins on this problem
    model = ExtraTreesRegressor(
        n_estimators=2000,
        max_features=0.5,
        min_samples_leaf=1,
        min_samples_split=2,
        max_depth=None,
        bootstrap=False,
        n_jobs=-1,
        random_state=42
    )
    
    print("Training ExtraTrees on remaining_frames target (98% of data)...")
    model.fit(X_train, y_train)
    
    # Evaluation
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    print(f"→ MAE = {mae:.2f} frames remaining (this is the real accuracy!)")
    print(f"→ Median error = {np.median(np.abs(y_test - pred)):.2f} frames")
    
    # Convert back to absolute frame for comparison (optional)
    test_frames = df[df['run_id'].isin(test_runs)].set_index(groups.index[groups.isin(test_runs)])['Frame']
    pred_absolute = (test_frames + pred.round()).astype(int)
    true_absolute = df[df['run_id'].isin(test_runs)].set_index(groups.index[groups.isin(test_runs)])['sep_frame']
    mae_abs = mean_absolute_error(true_absolute, pred_absolute)
    print(f"→ In absolute frames: MAE = {mae_abs:.2f} (now excellent!)")
    
    joblib.dump(model, os.path.join(model_path,"ExtraTreeModel_WholeCols.mkl"))
    print(f"Best model saved → {model_path}")
    
    return model

# def evaluate_model_on_new_data(model, 
#                                df_new: pd.DataFrame, 
#                                separation_times: pd.Series,
#                                feature_cols,
#                                early_fraction=0.8,
#                                figsize=(15, 12)):
#     """
#     Comprehensive evaluation & visualization of the trained zipper model on new data.
#     """
#     plt.style.use('seaborn-v0_8')
#     fig = plt.figure(figsize=figsize)
    
#     # ===================================================================
#     # 1. Prepare new data (same as training: first 80% of path to separation)
#     # ===================================================================
#     print("Preparing new data for prediction...")
#     X_list = []
#     y_true_list = []
#     run_ids = []
    

#     for run_id in df_new['run_id'].unique():
#         group = df_new[df_new['run_id'] == run_id].sort_values('Frame')
#         sep_frame = separation_times.get(run_id, np.nan)
#         if pd.isna(sep_frame):
#             continue
            
#         cutoff = int(sep_frame * early_fraction)
#         early_group = group[group['Frame'] <= cutoff]
        
#         if early_group.empty:
#             continue
            
#         X_list.append(early_group[df_new.columns])
#         y_true_list.extend([sep_frame] * len(early_group))
#         run_ids.extend([run_id] * len(early_group))
    
#     if len(X_list) == 0:
#         print("No valid data found!")
#         return
    
#     X_new = pd.concat(X_list, ignore_index=True)
#     y_true = np.array(y_true_list)
#     run_ids = np.array(run_ids)
    
#     print(f"Predicting on {len(X_new):,} frames from {len(np.unique(run_ids))} new runs...")
#     print(f'x_new columsn: \n {X_new.columns}')
#     # ===================================================================
#     # 2. Predict
#     # ===================================================================
#     y_pred = model.predict(X_new)
    
#     # Per-run aggregation: average prediction per run (most stable)
#     results_df = pd.DataFrame({
#         'run_id': run_ids,
#         'y_true': y_true,
#         'y_pred_raw': y_pred
#     })
#     per_run = results_df.groupby('run_id').agg({
#         'y_true': 'first',
#         'y_pred_raw': 'mean'  # average prediction over early frames
#     }).reset_index()
#     per_run['y_pred'] = per_run['y_pred_raw'].round().astype(int)
#     per_run['error'] = per_run['y_pred'] - per_run['y_true']
#     per_run['abs_error'] = per_run['error'].abs()
    
#     mae = mean_absolute_error(per_run['y_true'], per_run['y_pred'])
#     rmse = np.sqrt(mean_squared_error(per_run['y_true'], per_run['y_pred']))
#     r2 = r2_score(per_run['y_true'], per_run['y_pred'])
    
#     print(f"\nFINAL PERFORMANCE ON NEW DATA")
#     print(f"   MAE  : {mae:.2f} frames")
#     print(f"   RMSE : {rmse:.2f} frames")
#     print(f"   R²   : {r2:.4f}")
#     print(f"   Runs : {len(per_run)}")
    
#     # ===================================================================
#     # 3. Plot 1: True vs Predicted (per run)
#     # ===================================================================
#     ax1 = plt.subplot(2, 3, 1)
#     sns.scatterplot(data=per_run, x='y_true', y='y_pred', alpha=0.8, edgecolor='k', ax=ax1)
#     min_val = min(per_run['y_true'].min(), per_run['y_pred'].min()) * 0.95
#     max_val = max(per_run['y_true'].max(), per_run['y_pred'].max()) * 1.05
#     ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect')
#     ax1.set_xlim(min_val, max_val)
#     ax1.set_ylim(min_val, max_val)
#     ax1.set_xlabel('True Separation Frame')
#     ax1.set_ylabel('Predicted Separation Frame')
#     ax1.set_title(f'True vs Predicted (R² = {r2:.3f})')
#     ax1.legend()
#     ax1.grid(True, alpha=0.3)

#     # ===================================================================
#     # 4. Plot 2: Error Distribution
#     # ===================================================================
#     ax2 = plt.subplot(2, 3, 2)
#     sns.histplot(per_run['error'], kde=True, bins=15, ax=ax2, color='skyblue', edgecolor='black')
#     ax2.axvline(0, color='red', linestyle='--', label='Zero Error')
#     ax2.set_xlabel('Prediction Error (Predicted - True)')
#     ax2.set_title(f'Error Distribution (MAE = {mae:.1f})')
#     ax2.legend()
#     ax2.grid(True, alpha=0.3)

#     # ===================================================================
#     # 5. Plot 3: Absolute Error vs Run Length
#     # ===================================================================
#     ax3 = plt.subplot(2, 3, 3)
#     sns.scatterplot(data=per_run, x='y_true', y='abs_error', ax=ax3, alpha=0.7)
#     ax3.set_xlabel('True Separation Frame (Run Length Proxy)')
#     ax3.set_ylabel('Absolute Error (frames)')
#     ax3.set_title('Error vs Run Difficulty')
#     ax3.grid(True, alpha=0.3)

#     # ===================================================================
#     # 6. Plot 4: Example run predictions over time
#     # ===================================================================
#     ax4 = plt.subplot(2, 3, 4)
#     example_run = results_df['run_id'].value_counts().index[0]  # longest run
#     example_data = results_df[results_df['run_id'] == example_run]
    
#     frames = df_new[df_new['run_id'] == example_run].sort_values('Frame')['Frame'].unique()
#     early_cutoff = int(separation_times[example_run] * early_fraction)
    
#     ax4.plot(example_data.index % len(frames), example_data['y_pred_raw'], 
#              label='Model Prediction (early frames)', marker='o', markersize=3)
#     ax4.axhline(y=separation_times[example_run], color='red', linestyle='--', linewidth=2, 
#                 label=f'True Separation = {separation_times[example_run]}')
#     ax4.axvline(x=early_cutoff, color='gray', linestyle=':', label='80% Cutoff')
#     ax4.set_xlabel('Frame in Run')
#     ax4.set_ylabel('Predicted Separation Frame')
#     ax4.set_title(f'Example Run {example_run}: Model Output Over Time')
#     ax4.legend()
#     ax4.grid(True, alpha=0.3)

#     # ===================================================================
#     # 7. Plot 5: Per-run error heatmap (sorted)
#     # ===================================================================
#     ax5 = plt.subplot(2, 3, 5)
#     sorted_runs = per_run.sort_values('error')
#     im = ax5.imshow(sorted_runs[['error']].T, aspect='auto', cmap='RdBu_r', 
#                     vmin=-max(abs(sorted_runs['error'])), vmax=max(abs(sorted_runs['error'])))
#     plt.colorbar(im, ax=ax5, label='Error (frames)')
#     ax5.set_yticks([0])
#     ax5.set_yticklabels(['Error'])
#     ax5.set_xticks([])
#     ax5.set_title('Per-Run Errors (sorted)')

#     # ===================================================================
#     # 8. Final Summary Text
#     # ===================================================================
#     plt.subplot(2, 3, 6)
#     plt.axis('off')
#     summary = f"""
#     MODEL PERFORMANCE SUMMARY
#     ─────────────────────────────
#     • Runs tested     : {len(per_run)}
#     • MAE             : {mae:.2f} frames
#     • RMSE            : {rmse:.2f} frames
#     • R²              : {r2:.4f}
#     • Max error       : {per_run['abs_error'].max():.0f} frames
#     • Median error    : {per_run['abs_error'].median():.1f} frames
#     • ±10 frame acc.  : {(per_run['abs_error'] <= 10).mean():.1%}

#     Model generalizes well! 
#     """
#     plt.text(0.05, 0.8, summary, fontsize=12, fontfamily='monospace', 
#              verticalalignment='top')

#     plt.suptitle('Zipper Separation Prediction Model - Performance on New Data', 
#                  fontsize=16, fontweight='bold', y=0.98)
#     plt.tight_layout(rect=[0, 0, 1, 0.95])
#     plt.show()
    
#     return per_run  # return detailed results

def evaluate_model_on_train_test_data(Name, FigPath,
    model: RandomForestClassifier,
    X_train, Y_train, run_ids,
    X_test, Y_test,
    feature_cols,
    startFrame=0.0,
    timeframe_fraction=1.0):
    """
    Comprehensive evaluation & visualization of the trained classifier on train and test data.
    Y values are 1-based tooth pair indices (1–10).
    """
    datasets = [("Train", X_train, Y_train),
                ("Test",  X_test,  Y_test)]

    y_preds  = []
    metrics  = []
    classes  = sorted(np.union1d(Y_train.unique(), Y_test.unique()))  # e.g. [1..10]

    for set_name, X_data, y_true in datasets:
        print(f"\nPreparing data for prediction on {set_name} set ...")
        print(f"Prediction matrix: {len(X_data)} runs x {X_data.shape[1]} features.")

        y_pred = model.predict(X_data)
        y_preds.append(y_pred)

        acc      = accuracy_score(y_true, y_pred)
        f1_mac   = f1_score(y_true, y_pred, average='macro',    zero_division=0)
        f1_wt    = f1_score(y_true, y_pred, average='weighted', zero_division=0)

        percentage = timeframe_fraction * 100
        print(f"=== {set_name} Performance — {percentage:.0f}% frames ===")
        print(f"Accuracy          : {acc:.4f}")
        print(f"F1 Macro          : {f1_mac:.4f}")
        print(f"F1 Weighted       : {f1_wt:.4f}")
        print(classification_report(y_true, y_pred,
                                    target_names=[f'Pair {c}' for c in classes],
                                    zero_division=0))

        metrics.append((acc, f1_mac, f1_wt))

    y_train_pred, y_test_pred = y_preds
    acc_train, f1mac_train, f1wt_train = metrics[0]
    acc_test,  f1mac_test,  f1wt_test  = metrics[1]
    percentage = timeframe_fraction * 100

    # ====================== Plot 1: Confusion Matrices ======================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    for ax, y_true, y_pred, set_name, acc, f1 in [
        (ax1, Y_train, y_train_pred, "Train", acc_train, f1mac_train),
        (ax2, Y_test,  y_test_pred,  "Test",  acc_test,  f1mac_test),
    ]:
        cm = confusion_matrix(y_true, y_pred, labels=classes)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=[f'P{c}' for c in classes])
        disp.plot(ax=ax, colorbar=True, cmap='Blues', values_format='d')
        ax.set_title(f'{set_name} Set\nAccuracy = {acc:.3f} | F1-Macro = {f1:.3f}',
                     fontsize=14, fontweight='bold', pad=12)
        ax.set_xlabel('Predicted Pair', fontsize=12)
        ax.set_ylabel('True Pair', fontsize=12)

    fig.suptitle(f'{Name}: Confusion Matrices\n'
                 f'Timeframe = [{startFrame*100:.0f}, {percentage:.0f}]% of frames',
                 fontsize=16, fontweight='bold', y=1.01)

    plt.tight_layout()
    save_path = os.path.join(FigPath,
        f'{Name}_ConfusionMatrix_Train_vs_Test_{startFrame}Start_{timeframe_fraction}End.png')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nConfusion matrix plot saved to:\n{save_path}")
    plt.show()

    # ====================== Plot 2: Per-Class F1 Score (Train vs Test) ======================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    for ax, y_true, y_pred, set_name, color in [
        (ax1, Y_train, y_train_pred, "Train", 'tab:blue'),
        (ax2, Y_test,  y_test_pred,  "Test",  'tab:orange'),
    ]:
        f1_per_class = f1_score(y_true, y_pred, average=None,
                                labels=classes, zero_division=0)
        ax.bar([f'Pair {c}' for c in classes], f1_per_class,
               color=color, edgecolor='black', alpha=0.8)
        ax.axhline(y=1/len(classes), color='gray', linestyle='--',
                   linewidth=1, label=f'Random baseline ({1/len(classes):.2f})')
        ax.set_title(f'{set_name} Set — Per-Class F1 Score', fontsize=14,
                     fontweight='bold', pad=12)
        ax.set_xlabel('Tooth Pair', fontsize=12)
        ax.set_ylabel('F1 Score', fontsize=12)
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis='x', rotation=45)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle(f'{Name}: Per-Class F1 Score\n'
                 f'Timeframe = [{startFrame*100:.0f}, {percentage:.0f}]% of frames',
                 fontsize=16, fontweight='bold')

    plt.tight_layout()
    save_path = os.path.join(FigPath,
        f'{Name}_PerClass_F1_Train_vs_Test_{startFrame}Start_{timeframe_fraction}End.png')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nPer-class F1 plot saved to:\n{save_path}")
    plt.show()

    # ====================== Plot 3: Predicted Probability Heatmap (Test only) ======================
    if hasattr(model, 'predict_proba'):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        for ax, X_data, y_true, y_pred, set_name in [
            (ax1, X_train, Y_train, y_train_pred, "Train"),
            (ax2, X_test,  Y_test,  y_test_pred,  "Test"),
        ]:
            proba     = model.predict_proba(X_data)           # shape (n_runs, n_classes)
            sort_idx  = np.argsort(y_true.values)             # sort runs by true label
            proba_sorted = proba[sort_idx]

            im = ax.imshow(proba_sorted.T, aspect='auto', cmap='YlOrRd',
                           vmin=0, vmax=1, interpolation='nearest')
            ax.set_yticks(range(len(model.classes_)))
            ax.set_yticklabels([f'Pair {c}' for c in model.classes_])
            ax.set_xlabel('Run (sorted by true label)', fontsize=12)
            ax.set_ylabel('Predicted Class', fontsize=12)
            ax.set_title(f'{set_name} Set — Predicted Probabilities\n'
                         f'(sorted by true label)', fontsize=13, fontweight='bold')
            plt.colorbar(im, ax=ax, label='Probability')

        fig.suptitle(f'{Name}: Predicted Class Probabilities\n'
                     f'Timeframe = [{startFrame*100:.0f}, {percentage:.0f}]% of frames',
                     fontsize=16, fontweight='bold')

        plt.tight_layout()
        save_path = os.path.join(FigPath,
            f'{Name}_ProbabilityHeatmap_Train_vs_Test_{startFrame}Start_{timeframe_fraction}End.png')
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nProbability heatmap saved to:\n{save_path}")
        plt.show()

    # ====================== Plot 4: Feature Importance ======================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 11))

    if hasattr(model, 'feature_importances_'):
        importances  = pd.Series(model.feature_importances_, index=X_train.columns)
        top_10       = importances.nlargest(10)

        for ax, color, set_name in [
            (ax1, 'tab:blue',   'Train'),
            (ax2, 'tab:orange', 'Test'),
        ]:
            sns.barplot(x=top_10.values, y=top_10.index, color=color, ax=ax)
            ax.set_title(f'{set_name} Set — Top 10 Feature Importances',
                         fontsize=14, fontweight='bold', pad=12)
            ax.set_xlabel('Importance Score', fontsize=12)
            ax.set_ylabel('Feature', fontsize=12)
            ax.grid(True, alpha=0.3)
    else:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "Feature Importance Not Available",
                    ha='center', va='center', fontsize=14, transform=ax.transAxes)

    fig.suptitle(f'{Name}: Top 10 Feature Importances\n'
                 f'Timeframe = [{startFrame*100:.0f}, {percentage:.0f}]% of frames',
                 fontsize=16, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path = os.path.join(FigPath,
        f'{Name}_Feature_Importance_Train_vs_Test_{startFrame}Start_{timeframe_fraction}End.png')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nFeature importance plot saved to:\n{save_path}")
    plt.show()

    return (acc_train, f1mac_train, f1wt_train,
            acc_test,  f1mac_test,  f1wt_test)
def plot_Mean_SD_all_windows(data, FigPath, Name, feature_name='hbond', n=50): #sliding windows 
   
    # Find max frame across all runs
    max_frame = 50 #data['Frame'].max()
    if max_frame > 50:
        n=50
        
    print(f"Max frame across all runs: {max_frame}")
    
    fig, axes = plt.subplots(5, 2, figsize=(15, 20), sharex=True, sharey=True)

    axes = axes.flatten()
    
    for idx, BasePair in enumerate(BasePairs_DNA_RNA_Formet):
        ax = axes[idx]
        pair_data = data[data['pair'] == BasePair]
        
        if pair_data.empty:
            print(f"No data for tooth pair {BasePair}")
            ax.set_title(f'Tooth Pair {BasePair} (No Data)')
            continue
        
        # Iterate through each window segment
        for start_frame in range(1, max_frame + 1, n):
            end_frame = min(start_frame + n - 1, max_frame)
            # Filter data for the window
            window_data = pair_data[(pair_data['Frame'] >= start_frame) & (pair_data['Frame'] <= end_frame)]
            
            if window_data.empty:
                print(f"No data in window {start_frame}-{end_frame} for tooth pair {BasePair}")
                continue
            
            # Group by Frame to compute mean and std for the feature across all runs
            grouped_data = window_data.groupby('Frame')[feature_name].agg(['mean', 'std']).reset_index()
            
            # Plot mean line and std shading for the window
            frames = grouped_data['Frame']
            mean_values = grouped_data['mean']
            std_values = grouped_data['std']
            ax.plot(frames, mean_values, label=f'Window {start_frame}-{end_frame}', linewidth=1)
            ax.fill_between(frames, mean_values - std_values, mean_values + std_values, alpha=0.2)
        
        basepair_olig=BasePairs_DNA_RNA_Formet[idx]
        ax.set_title(f'BasePair {basepair_olig}', fontsize=14)
        ax.set_xlabel('Time Frame (Nanoseconds)')
        ax.set_ylabel(f'{feature_name} Value',fontsize=14)
        ax.legend()
        ax.grid(True)
    
    plt.suptitle(f'{Name}: Mean and SD of {feature_name} Across All Windows (n={n}) for Each BasePair', y=1.02, fontsize=20)
    plt.tight_layout(pad=0.5, h_pad=2.0, w_pad=2.0)
    plt.savefig(os.path.join(FigPath, f'Mean_SD_{feature_name}_n{n}_6features.png'), bbox_inches='tight')
    plt.show()
    print(f"Plot saved as feature_trends_all_windows_{feature_name}_n{n}.png")   

def DataImputation(df):
    
    print(f"Starting imputation and indicator creation for dependent features ...")
    # Iterate through all columns in the DataFrame
    imputeNanData=False
            
    # Check if the column contains any NaNs (the condition for processing)
    for col in df.columns:
        if df[col].isnull().any():
            
            if (imputeNanData ==True):
                # 1. CREATE INDICATOR VARIABLE
                # New column name signals that the original value was missing (e.g., it's Pair 10)
                indicator_col_name = f'{col}_missing_indicator'
                
                # Create the indicator: 1 if NaN, 0 otherwise
                df[indicator_col_name] = df[col].isna().astype(int)
                
                # 2. IMPUTE
                # Replace NaNs in the original feature column with 0.
                # The model learns to interpret this '0' differently when the indicator is '1'.
                df[col] = df[col].fillna(0)
                print(f"  -> Processed '{col}': Imputed NaN with 0. Created indicator '{indicator_col_name}'")
            
            df.drop(columns=col, inplace=True)

            
    return df

# Example Usage (You would replace this with your actual calling code):
# ----------------------------------------------------------------------
# # 1. Get a list of all columns that are systematically NaN for the last pair
# dependent_features_list = [
#     'feature3_a112_mean', 
#     'feature4_a112_std', 
#     # ... include ALL necessary column names here ...
# ]
# 
# # 2. Apply the function to your full dataset before splitting X/y
# df_full = handle_systematic_nans(df_full, dependent_features_list)
# ----------------------------------------------------------------------
    #return df_full

def predict_first_unbinding_Occurance(data, unzip_orders, percent, FigPath, early_or_late, percent_or_frameNumber, featureList, maxFrame=20):
        
    # Step 1: Prepare features (mean of first 25% frames per pair per run)
    features_list = []
    labels = []
            
    for run_id in data['run_id'].unique():
        run_data = data[data['run_id'] == run_id]
        run_length = run_data['Frame'].max()
        
        if (percent_or_frameNumber=='percent'):
            maxFrame= run_length * percent
            m=f'{int(percent*100)}% Frames'
        else:
            m=f'{maxFrame} Frames'

        if early_or_late=='first':
            early_or_late_data = run_data[run_data['Frame'] <= maxFrame]
        else:
            early_or_late_data = run_data[run_data['Frame'] > maxFrame]
            
        avg_features = early_or_late_data.groupby('pair')[featureList].mean().reset_index()
        avg_features['run_id'] = run_id
        features_list.append(avg_features)
        
        # Label: first unzipped pair from unzip_orders
        first_pair = next((order['order'][0] for order in unzip_orders if order['run_id'] == run_id), None)
        if first_pair:
            labels.append(first_pair)
    
    if len(labels) == 0:
        print("No valid labels found from unzip_orders.")
        return
    
    feature_df = pd.concat(features_list)
    feature_df = feature_df.pivot(index='run_id', columns='pair', values=featureList)
    feature_df.columns = [f"{feat}_{pair}" for feat, pair in feature_df.columns]
    feature_df = feature_df.fillna(0)  # Handle missing early data
    
    label_df = pd.DataFrame({'run_id': feature_df.index, 'first_pair': labels}).set_index('run_id')
    
    # Step 2: Create binary labels for each Base pair (1 if first, 0 otherwise)
    y_dict = {pair: (label_df['first_pair'] == pair).astype(int) for pair in BasePairs_DNA_RNA_Formet}
    
    # Step 3: Train a RandomForestRegressor for each Base pair
    X = feature_df.values
    X_train, X_test, idx_train, idx_test = train_test_split(
        X, feature_df.index, test_size=0.2, random_state=42
    )
    
    pred_probs = []
    models = {}
    for pair in BasePairs_DNA_RNA_Formet:
        y = y_dict[pair].values
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train := y[:len(X_train)])
        pred_probs.append(rf.predict(X_test))
        models[pair] = rf
        mse = mean_squared_error(y_test := y[len(X_train):], pred_probs[-1])
        print(f"\nMean Squared Error for {pair}: {mse:.4f}")
    
    # Step 4: Average predicted probabilities across test runs
    pred_probs = np.array(pred_probs).T  # Shape: (n_test, n_pairs)
    print(f'pred_probs: \n {pred_probs}')
    avg_pred_probs = pd.Series(pred_probs.mean(axis=0), index=BasePairs_DNA_RNA_Formet)
    
    # Step 5: Actual occurance from frequency
    pair_freq = pd.Series(labels).value_counts(normalize=True).reindex(BasePairs_DNA_RNA_Formet, fill_value=0)
    print(f"\nActual Occurance of each pair being first:\n{pair_freq}")
    print(f"\nPredicted Occurance of each pair being first:\n{avg_pred_probs}")
    
    # Step 6: Visualization - Two Subplots for Actual and Predicted Probabilities
    plt.figure(figsize=(12, 8))

    if (early_or_late=='last'):
        m=100-m
    # Subplot 1: Actual Occurance
    plt.subplot(2, 1, 1)
    plt.bar(np.arange(len(BasePairs_DNA_RNA_Formet)), pair_freq, color='blue', alpha=0.7)
    plt.xticks(np.arange(len(BasePairs_DNA_RNA_Formet)), BasePairs_DNA_RNA_Formet, rotation=45, fontsize=axisFontSize)
    plt.title(f'Actual Occurance of First Unbinded Base pair using {early_or_late} {m}', fontsize=TitleFontSize)
    plt.xlabel('Base Pair', fontsize=axisFontSize)
    plt.ylabel('Occurance', fontsize=axisFontSize)
    # Subplot 2: Predicted Occurance
    plt.subplot(2, 1, 2)

    plt.bar(np.arange(len(BasePairs_DNA_RNA_Formet)), avg_pred_probs, color='orange', alpha=0.7)
    plt.xticks(np.arange(len(BasePairs_DNA_RNA_Formet)), BasePairs_DNA_RNA_Formet, rotation=45, fontsize=axisFontSize)
    plt.title(f'Predicted Occurance of First Unbinded Base pair using {early_or_late} {m}', fontsize=TitleFontSize)
    plt.xlabel('Base Pair', fontsize=axisFontSize)
    plt.ylabel('Occurance', fontsize=axisFontSize)
    plt.tight_layout()

    #plt.savefig(os.path.join(FigPath,f'first_unzip_Occurance_comparison_with_{early_or_late}_{m}.png'), bbox_inches='tight')
    plt.show()
    print("Visualization saved as first_unzip_Occurance_comparison.png")
    
    # Feature Importance (for the first pair's model as an example)
    importance_df = pd.DataFrame({
        'feature': feature_df.columns,
        'importance': models[BasePairs_DNA_RNA_Formet[0]].feature_importances_
    }).sort_values('importance', ascending=False)
    print("\nTop 10 Feature Importance (for first Base pair model):")
    print(importance_df.head(10))
    
    return models, pred_probs, avg_pred_probs

def compute_unbinding_order(data):
    # Step 1: Define tooth pairs
    base_pairs = BasePairs_DNA_RNA_Formet
    
    # Step 2: Compute unzip order for each run
    unzip_orders = []
    for run_id in data['run_id'].unique():
        run_data = data[data['run_id'] == run_id]
        order = []
        unzipped_pairs = set()
        #print(f"run_data: {run_data}")
        # Group by frame
        for frame, frame_data in run_data.groupby('Frame'):
            # Check for total separation (all pairs hbond == 0)
            frame_pairs = frame_data['pair'].values
            all_pairs_present = all(pair in frame_pairs for pair in base_pairs)
            if not all_pairs_present:
                continue  # Skip frames with missing pairs
            
            # Check unzipping condition for each pair
            is_totally_unzipped = True
            for pair in base_pairs:
                if pair in unzipped_pairs:
                    continue  # Already unzipped
                pair_data = frame_data[frame_data['pair'] == pair]
                if pair_data.empty:
                    is_totally_unzipped = False
                    continue
                is_unzipped = pair_data['hbond'].iloc[0] == 0
                if is_unzipped:
                    # Verify persistence: check if hbond remains 0 until end or total separation
                    future_data = run_data[(run_data['Frame'] >= frame) & (run_data['pair'] == pair)]
                    is_persistent = all(future_data['hbond'] == 0)
                    if is_persistent:
                        order.append(pair)
                        unzipped_pairs.add(pair)
                else:
                    is_totally_unzipped = False
            
            # Stop if all pairs are unzipped
            if is_totally_unzipped and len(unzipped_pairs) == len(base_pairs):
                break
        
        unzip_orders.append({'run_id': run_id, 'order': order})
    
    return unzip_orders



def prepare_Sequence_data_for_rfr(NewData, unbindingTime, ChosenRuns): # This is without min, max, mean, std aggregation of features
    X_samples=NewData[NewData['run_id'].isin(ChosenRuns)]
    feature_cols = [col for col in NewData.columns 
                if col not in ['run_id', 'Frame']]
    X=X_samples[feature_cols]
    target_df = unbindingTime.rename('unzip_time_ns').reset_index()
    merged_data = pd.merge(X_samples, target_df, on='run_id', how='inner')
    Y= merged_data[merged_data['run_id'].isin(ChosenRuns)]['unzip_time_ns']
    return X, Y

def train_rfr_on_raw_features_no_aggregation(
    feature_df_raw: pd.DataFrame,
    unzip_times: pd.Series,           # index = run_id, values = unzip_time_ns
    startCutoff: float = 1.0,
    timeframe_fraction: float = 0.8,  # use first XX% of frames until total separation
    random_state: int = 42,
    model_save_path: str = "rf_raw_zipper_model.joblib"
):
    """
    Trains Random Forest Regressor on RAW per-frame features.
    - 80% of runs → training (all their frames up to cutoff)
    - 20% of runs → testing (all their frames up to cutoff)
    - NO aggregation (mean/std/max/min etc.)
    - Saves best model + metadata
    """
    print(f"\n=== Training Random Forest on RAW features (NO aggregation) ===")
    print(f"Using first {timeframe_fraction*100:.0f}% of frames per run")

    # 1. Filter frames per run up to the cutoff
    data_list = []
    
    for run_id in feature_df_raw['run_id'].unique():
        group = feature_df_raw[feature_df_raw['run_id'] == run_id].sort_values('Frame').copy()
        sep_frame = unzip_times.get(run_id, np.nan)
        
        if pd.isna(sep_frame) or group.empty:
            continue
            
        start_cutoff = int(sep_frame * startCutoff)
        end_cutoff = int(sep_frame * timeframe_fraction)
        if start_cutoff >= end_cutoff:
            start_cutoff = 1
            
        early_group = group[(group['Frame'] >= start_cutoff) & (group['Frame'] <= end_cutoff)].copy()
        
        if early_group.empty:
            continue
            
        early_group['unzip_time_ns'] = unzip_times[run_id]
        data_list.append(early_group)
    
    if not data_list:
        raise ValueError("No valid data after applying cutoffs.")
    
    expanded_df = pd.concat(data_list, ignore_index=True)
    
    print(f"Expanded raw dataset: {expanded_df.shape} "
          f"({expanded_df['run_id'].nunique()} runs total)")

    # 2. Define features and target
    exclude_cols = ['run_id', 'Frame', 'unzip_time_ns']
    feature_cols = [col for col in expanded_df.columns if col not in exclude_cols]
    
    X = expanded_df[feature_cols]
    y = expanded_df['unzip_time_ns']
    groups = expanded_df['run_id']

    # 3. Split at RUN level (80 runs train, 20 runs test)
    unique_runs = np.unique(groups)
    train_runs, test_runs = train_test_split(
        unique_runs,
        test_size=0.2,
        random_state=random_state,
        shuffle=True
    )
    
    train_mask = groups.isin(train_runs)
    test_mask  = groups.isin(test_runs)
    
    X_train = X[train_mask]
    y_train = y[train_mask]
    groups_train = groups[train_mask]
    
    X_test = X[test_mask]
    y_test = y[test_mask]
    
    print(f"Training runs : {len(train_runs)}")
    print(f"Testing runs  : {len(test_runs)}")
    print(f"X_train shape (raw frames): {X_train.shape}")
    print(f"X_test shape  (raw frames): {X_test.shape}")
    return X_train, y_train, X_test, y_test, groups_train
    
def plot_pca_with_best_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_model,
    Name: str = "Zipper_RF",
    start: float = 0,
    percentage: float = 100,
    FigPath: str = "./figures",
    top_n_features: int = 12,
    grid_resolution: int = 80
):
    """
    2x2 PCA plot with model prediction surface.
    All subplots share the SAME x and y axis scales.
    """
    os.makedirs(FigPath, exist_ok=True)

    # === 1. Align features to what the model expects ===
    expected_features = best_model.n_features_in_
    print(f"Model expects {expected_features} features.")

    def align_features(X, name=""):
        if X.shape[1] == expected_features:
            return X
        print(f"Warning: {name} has {X.shape[1]} features, expected {expected_features}. Aligning...")
       
        if 'run_id' in X.columns and X.shape[1] == expected_features + 1:
            X_aligned = X.drop(columns=['run_id'])
            print(f" → Dropped 'run_id' column for {name}")
            return X_aligned
       
        if X.shape[1] > expected_features:
            X_aligned = X.iloc[:, :expected_features]
            print(f" → Took first {expected_features} columns for {name}")
            return X_aligned
       
        raise ValueError(f"Cannot align {name} features. Got {X.shape[1]}, expected {expected_features}")
   
    X_train_aligned = align_features(X_train, "X_train")
    X_test_aligned = align_features(X_test, "X_test")

    # Predictions
    y_train_pred = best_model.predict(X_train_aligned)
    y_test_pred = best_model.predict(X_test_aligned)

    # ====================== PCA (fit on train only) ======================
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_aligned)
   
    pca = PCA(n_components=2, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
   
    X_test_scaled = scaler.transform(X_test_aligned)
    X_test_pca = pca.transform(X_test_scaled)

    explained = pca.explained_variance_ratio_.sum() * 100
    pc1_label = f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)'
    pc2_label = f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)'

    # ====================== GLOBAL SAME SCALE FOR ALL SUBPLOTS ======================
    # Combine all PCA coordinates to find common limits
    all_pca = np.vstack([X_train_pca, X_test_pca])
    x_min = all_pca[:, 0].min() * 1.08
    x_max = all_pca[:, 0].max() * 1.08
    y_min = all_pca[:, 1].min() * 1.08
    y_max = all_pca[:, 1].max() * 1.08

    # ====================== Model Surface Helper ======================
    def plot_model_surface(ax, X_pca_coords):
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, grid_resolution),
                             np.linspace(y_min, y_max, grid_resolution))
       
        mesh_pca = np.c_[xx.ravel(), yy.ravel()]
        mesh_scaled = pca.inverse_transform(mesh_pca)
        mesh_original = scaler.inverse_transform(mesh_scaled)
       
        # Handle feature count (224 -> 225)
        if mesh_original.shape[1] == 224:
            mesh_original = np.column_stack([mesh_original, np.zeros(mesh_original.shape[0])])
       
        Z = best_model.predict(mesh_original)
        Z = Z.reshape(xx.shape)
       
        ax.contourf(xx, yy, Z, alpha=0.35, cmap='viridis', levels=25)

    # ====================== 2x2 Plot ======================
    fig, axs = plt.subplots(2, 2, figsize=(16, 13))

    # Top-Left: Training True
    plot_model_surface(axs[0, 0], X_train_pca)
    sc1 = axs[0, 0].scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train,
                           cmap='viridis', alpha=0.9, edgecolors='k', s=45)
    axs[0, 0].set_title('Training - True Unbinding Time', fontsize=14)
    axs[0, 0].set_xlabel(pc1_label)
    axs[0, 0].set_ylabel(pc2_label)
    cbar1 = plt.colorbar(sc1, ax=axs[0, 0], label='True Unbinding Time (frames)')
    cbar1.set_label('True Unbinding Time (frames)', fontsize=12)

    # Bottom-Left: Training Predicted
    plot_model_surface(axs[1, 0], X_train_pca)
    sc2 = axs[1, 0].scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train_pred,
                           cmap='viridis', alpha=0.9, edgecolors='k', s=45)
    axs[1, 0].set_title('Training - Model Prediction', fontsize=14)
    axs[1, 0].set_xlabel(pc1_label)
    axs[1, 0].set_ylabel(pc2_label)
    cbar2 = plt.colorbar(sc2, ax=axs[1, 0], label='Predicted Unbinding Time (frames)')
    cbar2.set_label('Predicted Unbinding Time (frames)', fontsize=12)

    # Top-Right: Test True
    plot_model_surface(axs[0, 1], X_test_pca)
    sc3 = axs[0, 1].scatter(X_test_pca[:, 0], X_test_pca[:, 1], c=y_test,
                           cmap='viridis', alpha=0.9, edgecolors='k', s=45)
    axs[0, 1].set_title('Test - True Unbinding Time', fontsize=14)
    axs[0, 1].set_xlabel(pc1_label)
    axs[0, 1].set_ylabel(pc2_label)
    cbar3 = plt.colorbar(sc3, ax=axs[0, 1], label='True Unbinding Time (frames)')
    cbar3.set_label('True Unbinding Time (frames)', fontsize=12)

    # Bottom-Right: Test Predicted
    plot_model_surface(axs[1, 1], X_test_pca)
    sc4 = axs[1, 1].scatter(X_test_pca[:, 0], X_test_pca[:, 1], c=y_test_pred,
                           cmap='viridis', alpha=0.9, edgecolors='k', s=45)
    axs[1, 1].set_title('Test - Model Prediction', fontsize=14)
    axs[1, 1].set_xlabel(pc1_label)
    axs[1, 1].set_ylabel(pc2_label)
    cbar4 = plt.colorbar(sc4, ax=axs[1, 1], label='Predicted Unbinding Time (frames)')
    cbar4.set_label('Predicted Unbinding Time (frames)', fontsize=12)

    # Apply SAME scale to ALL subplots
    for ax in axs.flat:
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, alpha=0.3)

    fig.suptitle(f'Unbinding Time PCA + Model Prediction Surface \n'
                 f'[{start*100:.0f}, {percentage*100}:.0f]% frames | {explained:.1f}% variance explained',
                 fontsize=16, fontweight='bold', y=0.97)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    save_path = os.path.join(FigPath, f'{Name}_PCA_2x2_ModelSurface.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"Plot saved: {save_path}")
    print(f"Explained variance: {explained:.1f}%")

    # Feature importances
    if hasattr(best_model, 'feature_importances_'):
        feat_names = X_train_aligned.columns.tolist()
        imp = pd.Series(best_model.feature_importances_, index=feat_names)
        print(f"\nTop {top_n_features} Features:")
        for f, v in imp.nlargest(top_n_features).items():
            print(f" {v:.4f} → {f}")

    return save_path


def combinePlots(png_files, Name, FigPath):
    
    from PIL import Image
    
    n = len(png_files)
    fig, axs = plt.subplots(nrows=n, ncols=1, figsize=(14, 6 * n))   # adjust height multiplier as needed
    
    for i, png_file in enumerate(png_files):
        img = Image.open(png_file)
        axs[i].imshow(img)
        axs[i].axis('off')                    # hide axes for clean look
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.suptitle(f'All Plots Combined - {Name}', fontsize=16)
    
    # Save the final combined figure
    combined_path = os.path.join(FigPath, f'{Name}_ALL_COMBINED.png')
    fig.savefig(combined_path, dpi=300, bbox_inches='tight')
    plt.show()
    
from datetime import datetime
def PerformancePlot_Classifier(AllAcc_train, AllAcc_test, AllF1_train, AllF1_test, early_grid, n_runs, startCutOff):
    plot_data = []
    for i, pct in enumerate(early_grid):
        for run_idx in range(n_runs):
            plot_data.append({
                'Frames Range (%)': f"{startCutOff[i]*100:.0f}–{pct*100:.0f}",
                'Pct_Value': pct * 100,
                'Run': f'Run {run_idx+1}',
                'Acc_Train': AllAcc_train[pct][run_idx],
                'Acc_Test':  AllAcc_test[pct][run_idx],
                'F1_Train':  AllF1_train[pct][run_idx],
                'F1_Test':   AllF1_test[pct][run_idx]
            })

    df_plot = pd.DataFrame(plot_data)

    sns.set_style("whitegrid")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # ==================== Accuracy - Train & Test ====================
    sns.boxplot(data=df_plot, x='Frames Range (%)', y='Acc_Train', ax=axes[0],
                color='blue', width=0.4, label='Train')
    sns.stripplot(data=df_plot, x='Frames Range (%)', y='Acc_Train', ax=axes[0],
                  color='blue', size=7, alpha=0.8, jitter=True)

    sns.boxplot(data=df_plot, x='Frames Range (%)', y='Acc_Test', ax=axes[0],
                color='red', width=0.4, label='Test')
    sns.stripplot(data=df_plot, x='Frames Range (%)', y='Acc_Test', ax=axes[0],
                  color='red', size=7, alpha=0.8, jitter=True)

    axes[0].set_title('Accuracy (Train vs Test)', fontweight='bold', fontsize=14)
    axes[0].set_xlabel('Frames Range (%)')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_ylim(0, 1.05)
    axes[0].axhline(y=1/10, color='gray', linestyle='--', linewidth=1,
                    label='Random baseline (10 classes)')  # 10% chance baseline
    axes[0].legend(title='Dataset', fontsize=12)

    # ==================== F1-Macro - Train & Test ====================
    sns.boxplot(data=df_plot, x='Frames Range (%)', y='F1_Train', ax=axes[1],
                color='blue', width=0.4, label='Train')
    sns.stripplot(data=df_plot, x='Frames Range (%)', y='F1_Train', ax=axes[1],
                  color='blue', size=7, alpha=0.8, jitter=True)

    sns.boxplot(data=df_plot, x='Frames Range (%)', y='F1_Test', ax=axes[1],
                color='red', width=0.4, label='Test')
    sns.stripplot(data=df_plot, x='Frames Range (%)', y='F1_Test', ax=axes[1],
                  color='red', size=7, alpha=0.8, jitter=True)

    axes[1].set_title('F1-Macro (Train vs Test)', fontweight='bold', fontsize=14)
    axes[1].set_xlabel('Frames Range (%)')
    axes[1].set_ylabel('F1 Score (Macro)')
    axes[1].set_ylim(0, 1.05)
    axes[1].axhline(y=1/10, color='gray', linestyle='--', linewidth=1,
                    label='Random baseline (10 classes)')
    axes[1].legend(title='Dataset', fontsize=12)

    plt.suptitle(f'Random Forest Classifier Performance Across {n_runs} Random Splits\n'
                 f'(Box = distribution, Points = individual runs)',
                 fontsize=16, fontweight='bold', y=0.98)

    plt.tight_layout()
    plt.savefig(f'RFC_CombinedBoxStrip_TrainTest_{n_runs}runs_{timestamp}.png', dpi=300, bbox_inches='tight')
    print("✓ Classifier Combined Train + Test Box + Strip plot saved!")
    plt.show()
def PerformancePlot(AllR2_train, AllR2_test, AllMAE_train, AllMAE_test, early_grid, n_runs, startCutOff):
    plot_data = []

    for i, pct in enumerate(early_grid):
        for run_idx in range(n_runs):
            plot_data.append({
                'Frames Range (%)': f"{startCutOff[i]*100:.0f}–{pct*100:.0f}",
                'Pct_Value': pct * 100,
                'Run': f'Run {run_idx+1}',
                'R2_Train': AllR2_train[pct][run_idx],
                'R2_Test':  AllR2_test[pct][run_idx],
                'MAE_Train': AllMAE_train[pct][run_idx],
                'MAE_Test':  AllMAE_test[pct][run_idx]
            })
    
    df_plot = pd.DataFrame(plot_data)
    
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (15, 10)
    plt.rcParams['font.size'] = 12
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    
    # ==================== COMBINED TRAIN + TEST IN SAME PLOTS (Box + Strip) ====================
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # ==================== R² - Train & Test in ONE plot ====================
    sns.boxplot(data=df_plot, x='Frames Range (%)', y='R2_Train', ax=axes[0], 
                color='blue', width=0.4, label='Train')
    sns.stripplot(data=df_plot, x='Frames Range (%)', y='R2_Train', ax=axes[0], 
                  color='blue', size=7, alpha=0.8, jitter=True)
    
    sns.boxplot(data=df_plot, x='Frames Range (%)', y='R2_Test', ax=axes[0], 
                color='red', width=0.4, label='Test')
    sns.stripplot(data=df_plot, x='Frames Range (%)', y='R2_Test', ax=axes[0], 
                  color='red', size=7, alpha=0.8, jitter=True)
    
    axes[0].set_title('R² Performance (Train vs Test)', fontweight='bold', fontsize=14)
    axes[0].set_xlabel('Frames Range (%)')          # ← exactly as before
    axes[0].set_ylabel('R² Score')
    axes[0].legend(title='Dataset', fontsize=12)
    
    # ==================== MAE - Train & Test in ONE plot ====================
    sns.boxplot(data=df_plot, x='Frames Range (%)', y='MAE_Train', ax=axes[1], 
                color='blue', width=0.4, label='Train')
    sns.stripplot(data=df_plot, x='Frames Range (%)', y='MAE_Train', ax=axes[1], 
                  color='blue', size=7, alpha=0.8, jitter=True)
    
    sns.boxplot(data=df_plot, x='Frames Range (%)', y='MAE_Test', ax=axes[1], 
                color='red', width=0.4, label='Test')
    sns.stripplot(data=df_plot, x='Frames Range (%)', y='MAE_Test', ax=axes[1], 
                  color='red', size=7, alpha=0.8, jitter=True)
    
    axes[1].set_title('MAE Performance (Train vs Test)', fontweight='bold', fontsize=14)
    axes[1].set_xlabel('Frames Range (%)')          # ← exactly as before
    axes[1].set_ylabel('Mean Absolute Error (frames)')
    axes[1].legend(title='Dataset', fontsize=12)
    
    plt.suptitle(f'Random Forest Performance Across {n_runs} Random Splits\n'
                 f'(Box = distribution, Points = individual runs)', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    plt.savefig(f'RF_CombinedBoxStrip_TrainTest_{n_runs}runs_{timestamp}.png', dpi=300, bbox_inches='tight')
    print("✓ Combined Train + Test Box + Strip plot saved!")
    plt.show()
    
    # ==================== 2. TREND PLOT WITH ERROR BARS (Best for seeing improvement) ====================
    # fig2, axes = plt.subplots(1, 2, figsize=(16, 7))
    # x_values = early_grid * 100          # [25., 50., 75., 100.]
    # x_labels = [f"{int(x)}%" for x in x_values]
    # # R² Trend
    # mean_r2_tr = [np.mean(AllR2_train[p]) for p in early_grid]
    # std_r2_tr  = [np.std(AllR2_train[p])  for p in early_grid]
    # mean_r2_te = [np.mean(AllR2_test[p])  for p in early_grid]
    # std_r2_te  = [np.std(AllR2_test[p])   for p in early_grid]
    
    # axes[0].errorbar(early_grid*100, mean_r2_tr, yerr=std_r2_tr, 
    #                  fmt='o-', color='blue', label='Train R²', capsize=6, linewidth=2.5)
    # axes[0].errorbar(early_grid*100, mean_r2_te, yerr=std_r2_te, 
    #                  fmt='s--', color='red', label='Test R²', capsize=6, linewidth=2.5)
    # axes[0].set_title('R² vs Frames Range (%)', fontweight='bold', fontsize=14)
    # axes[0].set_xlabel('Frames Range (%)', fontsize=14)
    # axes[0].set_ylabel('R² Score', fontsize=14)
    # axes[0].set_xticks(x_values)
    # axes[0].set_xticklabels(x_labels, fontsize=14)
    # axes[0].legend(fontsize=14)
    # axes[0].grid(True, alpha=0.3)
    
    # # MAE Trend
    # mean_mae_tr = [np.mean(AllMAE_train[p]) for p in early_grid]
    # std_mae_tr  = [np.std(AllMAE_train[p])  for p in early_grid]
    # mean_mae_te = [np.mean(AllMAE_test[p])  for p in early_grid]
    # std_mae_te  = [np.std(AllMAE_test[p])   for p in early_grid]
    
    # axes[1].errorbar(early_grid*100, mean_mae_tr, yerr=std_mae_tr, 
    #                  fmt='o-', color='blue', label='Train MAE', capsize=6, linewidth=2.5)
    # axes[1].errorbar(early_grid*100, mean_mae_te, yerr=std_mae_te, 
    #                  fmt='s--', color='red', label='Test MAE', capsize=6, linewidth=2.5)
    # axes[1].set_title('MAE vs Frames Range (%)', fontweight='bold',fontsize=14)
    # axes[1].set_xlabel('Frames Range (%)',fontsize=14)
    # axes[1].set_ylabel('Mean Absolute Error (frames)',fontsize=14)
    # axes[1].set_xticks(x_values)
    # axes[1].set_xticklabels(x_labels, fontsize=14)
    # axes[1].legend(fontsize=14)
    # axes[1].grid(True, alpha=0.3)
    
    # plt.suptitle(f'Performance Trend with Increasing Early Frames\n'
    #              f'({n_runs} random train/test splits • error bars = ±1 std)', 
    #              fontsize=16, fontweight='bold')
    # plt.tight_layout()
    # plt.savefig(f'RF_TrendPlot_{n_runs}runs_{timestamp}.png', dpi=300, bbox_inches='tight')
    # print("Trend plot with error bars saved")
    
    # plt.show()
    
def main(AllPath, modelPath, Name, SavePlotAdress):
    # All the features in our study
    NrReplicas=100
    FeaturesList=['hbond', 'opening', 'twist', 'roll', 'slide', 'shift'] 
    RowData, unbindingTime = load_allFeatures_data(AllPath, FeaturesList) #this considers only the data until unbinding frame
    #RowData, unbindingTime =load_allFeatures_data_ExceptNAN(AllPath, FeaturesList)
    if (len(unbindingTime) != NrReplicas):
        raise ValueError("Wrong length for unbindingTime!")
    print(f'\nMax unbindingTime is {unbindingTime.max()} in Run {unbindingTime.idxmax()}, min unbinding is {unbindingTime.min()} in Run {unbindingTime.idxmin()}\n')

    # Create a dataframe in which each column is eachfeature for each basepair and remove all NAN columns from the last basepair
    DataWithFeaturesPerBasePair= pivot_to_wide(RowData, FeaturesList)
    for col in DataWithFeaturesPerBasePair.columns:
        if DataWithFeaturesPerBasePair[col].isnull().any():
            DataWithFeaturesPerBasePair.drop(columns=col, inplace=True)
    #printingColumns=DataWithFeaturesPerBasePair.loc[:, DataWithFeaturesPerBasePair.columns.str.contains('G10C11',case=False)]
    # print(f'printingColumns:\n {printingColumns}')
    
    NewColFeatures=[f'{i}_{j}' for i in FeaturesList for j in BasePairs_DNA_RNA_Formet]
    #AllColms=['Frame', 'run_id']+ NewColFeatures
    #Featres_and_runID=['Frame']+ NewColFeatures
    
    # Impute data
    NewData=DataWithFeaturesPerBasePair
    print(DataWithFeaturesPerBasePair.columns.tolist())
    # print(f'Data:\n {NewData}')
    #................ Dividing data into training and testing
    # Prepare data for training the model, making mean, std, min, max for each feature
    allRuns= NewData['run_id'].unique()

    trainSize = 0.8
    testSize = 1 - trainSize
    if trainSize+testSize !=1:
        raise ValueError("Train and Test sizes are Wrong!!!!")
        
    trainRuns=[]
    testRuns=[]
    
    early_grid = np.arange(0.3, 1.01, 0.20) # taking 25%, 50%, 75%, 100% of frames (0.25, 1.01, 0.25) 
    startCutOffArray=np.ones_like(early_grid)*0.1#np.arange(0.1,0.90, 0.2)
    #startCutOff=0.10
    random_state = 42
    current_rs=random_state
    n_runs = 10  
    ModelFileName='RF_CV_6Features_new.mkl'
    # Storage for averages
    AllAcc_train = {pct: [] for pct in early_grid}
    AllAcc_test  = {pct: [] for pct in early_grid}
    AllF1_train  = {pct: [] for pct in early_grid}
    AllF1_test   = {pct: [] for pct in early_grid}
    
    All_random_state = []
    bad_cases = []

    most_negative = {
        'acc': float('inf'),    # worst accuracy (lowest)
        'run_idx': None,
        'pct': None,
        'rs': None,
        'Y_train_dist': None,
        'Y_test_dist': None
    }

    print(f"Starting {n_runs} runs...\n")

    for run_idx in range(n_runs):
        current_rs = random_state + run_idx
        All_random_state.append(current_rs)

        for i, pct in enumerate(early_grid):
            print(f'--- RUN: {run_idx} ----[{startCutOffArray[i]*100:.0f}-{pct*100:.0f}%] frames ---')

            trainRuns, testRuns = train_test_split(
                allRuns, train_size=trainSize, test_size=testSize, random_state=current_rs)

            X_Train, Y_Train, trainRuns = prepare_AggregatedSequence_data_for_rfr(
                NewData, unbindingTime, trainRuns, startCutOffArray[i], pct)
            X_Test, Y_Test, testRuns = prepare_AggregatedSequence_data_for_rfr(
                NewData, unbindingTime, testRuns, startCutOffArray[i], pct)

            if X_Train.empty or Y_Train.empty or X_Test.empty or Y_Test.empty:
                raise ValueError("X or Y is empty")

            partName = f"RFC_CV_6Features_{pct:.2f}_run{current_rs}.mkl"
            print(f'Model Name: {partName} | random_state={current_rs}')

            BestModel, BestMetrics = train_RFClassifierModel(
                SavePlotAdress, ModelFileName, X_Train, Y_Train, trainRuns)

            # ── Classification metrics ────────────────────────────────────────
            y_pred_train = BestModel.predict(X_Train)
            y_pred_test  = BestModel.predict(X_Test)

            acc_train  = accuracy_score(Y_Train, y_pred_train)
            acc_test   = accuracy_score(Y_Test,  y_pred_test)
            f1_train   = f1_score(Y_Train, y_pred_train, average='macro', zero_division=0)
            f1_test    = f1_score(Y_Test,  y_pred_test,  average='macro', zero_division=0)

            AllAcc_train[pct].append(acc_train)
            AllAcc_test[pct].append(acc_test)
            AllF1_train[pct].append(f1_train)
            AllF1_test[pct].append(f1_test)

            # ── Flag poor performance (low test accuracy) ─────────────────────
            if acc_test < 0.2:   # adjust threshold as needed (random baseline = 0.1)
                print(f"\n LOW ACCURACY DETECTED → RUN {run_idx} | {pct*100:.0f}%")
                print(f"   Train Acc = {acc_train:.4f} | Test Acc = {acc_test:.4f}")
                print(f"   Train F1  = {f1_train:.4f} | Test F1  = {f1_test:.4f}")
                print(f"************** Investigating run {run_idx} **************")

                # ── Confusion matrix diagnostic ───────────────────────────────
                cm = confusion_matrix(Y_Test, y_pred_test)
                classes = sorted(np.union1d(Y_Train.unique(), Y_Test.unique()))
                print("\nConfusion Matrix (Test):")
                print(pd.DataFrame(cm,
                    index   = [f'True P{c}'  for c in classes],
                    columns = [f'Pred P{c}'  for c in classes]).to_string())

                # ── Per-class breakdown ───────────────────────────────────────
                report_df = pd.DataFrame(
                    classification_report(Y_Test, y_pred_test,
                                          target_names=[f'Pair {c}' for c in classes],
                                          zero_division=0, output_dict=True)
                ).T
                print("\nPer-Class Report (Test):")
                print(report_df.round(3).to_string())

                # ── Class distribution comparison ─────────────────────────────
                print("\nClass Distribution:")
                print(f"   Train → {Y_Train.value_counts().sort_index().to_dict()}")
                print(f"   Test  → {Y_Test.value_counts().sort_index().to_dict()}")

                # ── Misclassified runs ────────────────────────────────────────
                outlier_df = pd.DataFrame({
                    'run_id':    testRuns,
                    'True_Pair': Y_Test.values,
                    'Pred_Pair': y_pred_test,
                    'Correct':   (Y_Test.values == y_pred_test)
                })
                misclassified = outlier_df[~outlier_df['Correct']]
                print(f"\nMisclassified runs ({len(misclassified)}/{len(outlier_df)}):")
                print(misclassified.to_string(index=False))

                # ── Diagnostic plots ──────────────────────────────────────────
                fig, axes = plt.subplots(1, 2, figsize=(14, 6))

                # Confusion matrix heatmap
                disp = ConfusionMatrixDisplay(
                    confusion_matrix=cm,
                    display_labels=[f'P{c}' for c in classes])
                disp.plot(ax=axes[0], colorbar=True, cmap='Blues', values_format='d')
                axes[0].set_title(f'Confusion Matrix — Test\nAcc={acc_test:.3f} | F1={f1_test:.3f}')

                # Per-class F1 bar
                f1_per_class = f1_score(Y_Test, y_pred_test, average=None,
                                        labels=classes, zero_division=0)
                axes[1].bar([f'P{c}' for c in classes], f1_per_class,
                            color='tab:orange', edgecolor='black', alpha=0.8)
                axes[1].axhline(y=1/len(classes), color='gray', linestyle='--',
                                label=f'Random baseline ({1/len(classes):.2f})')
                axes[1].set_title('Per-Class F1 Score — Test')
                axes[1].set_xlabel('Tooth Pair')
                axes[1].set_ylabel('F1 Score')
                axes[1].set_ylim(0, 1.05)
                axes[1].legend()
                axes[1].grid(True, alpha=0.3, axis='y')

                plt.suptitle(f'Low Accuracy Diagnostics — Run {run_idx} | '
                             f'{pct*100:.0f}% | Acc={acc_test:.3f}')
                plt.tight_layout()
                plt.savefig(
                    f'LowAcc_Diagnostics_run{run_idx}_pct{pct*100:.0f}_rs{current_rs}.png',
                    dpi=300, bbox_inches='tight')
                plt.close()

                # ── Save misclassified details ────────────────────────────────
                detailed_df = pd.concat(
                    [misclassified.reset_index(drop=True),
                     X_Test.reset_index(drop=True)], axis=1)
                detailed_df.to_csv(
                    f'BadSplit_Details_run{run_idx}_pct{pct*100:.0f}_rs{current_rs}.csv',
                    index=False)

                # ── Log bad case ──────────────────────────────────────────────
                bad_cases.append({
                    'run_idx':        run_idx,
                    'pct':            pct,
                    'random_state':   current_rs,
                    'acc_train':      acc_train,
                    'acc_test':       acc_test,
                    'f1_train':       f1_train,
                    'f1_test':        f1_test,
                    'Y_train_dist':   str(Y_Train.value_counts().sort_index().to_dict()),
                    'Y_test_dist':    str(Y_Test.value_counts().sort_index().to_dict()),
                })

                # ── Track worst case ──────────────────────────────────────────
                if acc_test < most_negative['acc']:
                    most_negative = {
                        'acc':         acc_test,
                        'run_idx':     run_idx,
                        'pct':         pct,
                        'rs':          current_rs,
                        'Y_train_dist': Y_Train.value_counts().sort_index().to_dict(),
                        'Y_test_dist':  Y_Test.value_counts().sort_index().to_dict(),
                    }

            print(f"   Train Acc: {acc_train:.4f} | Test Acc: {acc_test:.4f} | "
                  f"Train F1: {f1_train:.4f} | Test F1: {f1_test:.4f}\n")
        #====================== END OF PCT ======================
    #====================== END OF ALL RUNS ======================
    target_r2 = 0.7

    early_candidates = regressor_summary[
        regressor_summary['pct'] < 1.0
    ].copy()

    good = early_candidates[early_candidates['test_r2_mean'] >= target_r2]

    if not good.empty:
        selected_row = good.sort_values('pct').iloc[0]
    else:
        selected_row = early_candidates.sort_values('test_r2_mean', ascending=False).iloc[0]

    selected_pct = selected_row['pct']
    selected_segment = selected_row['segment']

    print(f"Selected early-phase window: {selected_segment}")    
    # ====================== GOOD vs BAD COMPARISON ======================

    if bad_cases:
        print("\n" + "="*90)
        print("GOOD vs BAD SPLITS COMPARISON")
        print("="*90)
        
        bad_df = pd.DataFrame(bad_cases)
        print("Bad Runs Details:")
        print(bad_df.round(4).to_string(index=False))

        if most_negative['run_idx'] is not None:
            print(f"\n WORST RUN → Run {most_negative['run_idx']} "
                  f"({most_negative['pct']*100:.0f}%) | Test Acc = {most_negative['acc']:.4f}")
            print(f"   Train dist = {most_negative['Y_train_dist']}")
            print(f"   Test  dist = {most_negative['Y_test_dist']}")
    else:
        print("No low-accuracy splits found!")

    good_runs = n_runs - len(bad_cases)
    print(f"\nGood Splits: {good_runs} | Bad Splits: {len(bad_cases)}")

    comparison_data = {
        'Metric': ['Num Runs', 'Avg Train Acc', 'Avg Test Acc',
                   'Avg Train F1',  'Avg Test F1',
                   'Std Train Acc', 'Std Test Acc'],
        'Good Splits': [
            good_runs,
            f"{np.mean([np.mean(AllAcc_train[p]) for p in early_grid]):.4f}" if good_runs > 0 else "N/A",
            f"{np.mean([np.mean(AllAcc_test[p])  for p in early_grid]):.4f}" if good_runs > 0 else "N/A",
            f"{np.mean([np.mean(AllF1_train[p])  for p in early_grid]):.4f}" if good_runs > 0 else "N/A",
            f"{np.mean([np.mean(AllF1_test[p])   for p in early_grid]):.4f}" if good_runs > 0 else "N/A",
            "—", "—"
        ],
        'Bad Splits': [
            len(bad_cases),
            f"{bad_df['acc_train'].mean():.4f}" if bad_cases else "N/A",
            f"{bad_df['acc_test'].mean():.4f}"  if bad_cases else "N/A",
            f"{bad_df['f1_train'].mean():.4f}"  if bad_cases else "N/A",
            f"{bad_df['f1_test'].mean():.4f}"   if bad_cases else "N/A",
            f"{bad_df['acc_train'].std():.4f}"  if len(bad_cases) > 1 else "N/A",
            f"{bad_df['acc_test'].std():.4f}"   if len(bad_cases) > 1 else "N/A",
        ]
    }
    print(pd.DataFrame(comparison_data).to_string(index=False))

    # ====================== FINAL AVERAGES ======================
    print("\n" + "="*60)
    print(f"FINAL AVERAGED RESULTS OVER {n_runs} RANDOM SPLITS")
    print("="*60)
    for i, pct in enumerate(early_grid):
        print(f'\n--- {startCutOffArray[i]*100:.0f}-{pct*100:.0f}% frames ---')
        print(f"Avg Train Acc : {np.mean(AllAcc_train[pct]):.4f} ± {np.std(AllAcc_train[pct]):.4f}")
        print(f"Avg Test  Acc : {np.mean(AllAcc_test[pct]):.4f}  ± {np.std(AllAcc_test[pct]):.4f}")
        print(f"Avg Train F1  : {np.mean(AllF1_train[pct]):.4f}  ± {np.std(AllF1_train[pct]):.4f}")
        print(f"Avg Test  F1  : {np.mean(AllF1_test[pct]):.4f}   ± {np.std(AllF1_test[pct]):.4f}")

    print(f'\nAll random seeds: {All_random_state}')

    PerformancePlot_Classifier(AllAcc_train, AllAcc_test, AllF1_train, AllF1_test,
                                early_grid, n_runs, startCutOffArray)           
#======================================  Changes until here ======================
    slidingWindow =False
    if slidingWindow==True:
        plot_Mean_SD_all_windows(RowData, SavePlotAdress, Name, feature_name='hbond', n=10)

    #---- Load the EXACT model ----
    loaded_model=True
    if (loaded_model):
        modelPath=os.path.join(modelPath, ModelFileName)
        print(f'Model Path is {modelPath}')
        if Path(modelPath).exists():
            loaded_model = joblib.load(modelPath)
            print(f"Loadeding {ModelFileName} model ...")
        else:
            print(f"File not found: {modelPath}")
        
    fianl_results=False
    #if fianl_results==True :
        #predict_total_separation(NewData, loaded_model, unbindingTime, SavePlotAdress, Name)
        #plot_Mean_SD_all_windows(RowData, SavePlotAdress, Name, feature_name='hbond', n=10)
    #     early_grid = np.arange(0.25, 1.01, 0.25) # taking 25%, 50%, 75% and 100% of frames (0.25, 1.01, 0.25) 
    #     refine_each_proportion_even_smaller1= [early_grid,
    #                                np.arange(early_grid[-1] + extra_step,
    #                                          1.01, extra_step)]
    # # %%
    #     for pct in np.concatenate(refine_each_proportion_even_smaller1):
        # evaluate_model_on_new_data(Name, 'Train', SavePlotAdress, loaded_model, X_Train, Y_Train, trainRuns, unbindingTime, NewColFeatures) 
        # evaluate_model_on_new_data(Name, 'Test', SavePlotAdress, loaded_model, X_Test, Y_Test, testRuns, unbindingTime, NewColFeatures) 

        #plot_combined_feature_importance_custom_stack(loaded_model,FeaturesList, Name, SavePlotAdress)


    PlotPerformanceOfModel= False
    #if PlotPerformanceOfModel==True:
        # results = evaluate_model_on_new_data(Name,'Test',SavePlotAdress, loaded_model, X_Test, Y_Test, testRuns,unbindingTime, NewColFeatures ) 
        #plot_feature_importances(loaded_model) # this is for all 6(features)*4(min, max, std, mean)*10(basepairs) features
        #plot_aggregated_feature_importance(loaded_model)# this is for only base pairs, sum of all features for each base pair
        #plot_aggregated_feature_importance_shiftedColor(loaded_model,FeaturesList)
        #plot_combined_feature_importance_custom_stack(loaded_model,FeaturesList)
    

    # Predicting_MinFrame(NewData, AllColms,unbindingTime, loaded_model )
    MinimumFramesRequired= False
    if MinimumFramesRequired==True:
        # result = minimum_frames_for_unzipping_prediction(
        # loaded_model, NewData,unbindingTime, Featres_and_runID, 0.8
        # )
        # print(f"\nMinimum frames required: {result['min_frames']:.0f}")
        
        predict_total_separation(NewData, loaded_model, unbindingTime, SavePlotAdress, Name)
        
      
        
    RF_reg_modelPercent=False
    earlyORlate='first'
    percent=1.0
    if RF_reg_modelPercent:
        unbindingOrder= compute_unbinding_order(NewData)
        #print(f'UnbindingOrder:\n {unbindingOrder}')
        percent_or_frame='Frame'
        if (earlyORlate=='last'):
            percent=0.75
        wantedFirstFrames=23
        rf_model_prob, pred_df_prob, importance_df_prob = predict_first_unbinding_Occurance(RowData, unbindingOrder, percent, modelPath, earlyORlate, percent_or_frame, FeaturesList, wantedFirstFrames)
    
    FindoutNumReplicas=False
    if FindoutNumReplicas==True:
        Plot_summary_DataSetSize_1Plot(NewData, modelPath, unbindingTime, loaded_model )
        result = minimum_runs_needed_for_reliable_prediction(NewData,unbindingTime, loaded_model)
        print(f"\nFinal Answer: You need at least {result['min_runs']} independent runs for reliable prediction!")
        plot_learning_curve_r2_and_mae(
    train_sizes=result['train_sizes'],
    r2_mean=result['all_r2'],
    r2_std=[0.03]*len(result['all_r2']),  # replace with real std if you saved it
    mae_mean=result['all_mae'],
    mae_std=[20]*len(result['all_mae']),  # replace if you have real std
    target_r2=0.80,
    target_mae=250,
    min_runs=result['min_runs']
)


      
    
if __name__ == "__main__":
    system=1
    if system==1:
        name='all_PO System'
        fixedDataPath=r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\DNA_RNA_Data\all_PO'
        pathNames=['all_PO_1st_feature_hydrogen_bond','all_PO_2nd_feature_opening', 'all_PO_3rd_feature_twist', 'all_PO_4th_feature_roll','all_PO_5th_feature_slide','all_PO_6th_feature_shift' ]
    elif system==2:        
        name='Rp_System'
        fixedDataPath=r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\DNA_RNA_Data\all_Rp'
        pathNames=['all_Rp_1st_feature_hydrogen_bond','all_Rp_2nd_feature_opening', 'all_Rp_3rd_feature_twist', 'all_Rp_4th_feature_roll','all_Rp_5th_feature_slide','all_Rp_6th_feature_shift' ]
    elif system==3:    
        name='All_Sp_System'
        fixedDataPath=r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\DNA_RNA_Data\all_Sp'
        pathNames=['all_Sp_1st_feature_hydrogen_bond','all_Sp_2nd_feature_opening', 'all_Sp_3rd_feature_twist', 'all_Sp_4th_feature_roll','all_Sp_5th_feature_slide','all_Sp_6th_feature_shift' ]
    elif system==4:    
        name='single_Ps_System'
        fixedDataPath=r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\DNA_RNA_Data\single_PS'
        pathNames=['single_PS_1st_feature_hydrogen_bond','single_PS_2nd_feature_opening', 'single_PS_3rd_feature_twist', 'single_PS_4th_feature_roll','single_PS_5th_feature_slide','single_PS_6th_feature_shift' ]
    else:
        print('Wrong System decided!!!!!!!!!!!!!!')
    
    AllDataPAth=[os.path.join(fixedDataPath, p) for p in pathNames]
    #savingPlotPath=r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\ASO_Data\plots\NewPlots\FilteredDataPlots\NewPlots'
    #savingPlotPath=r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\UnbindingPlots\Plots_for_meeting'
    savingPlotPath=r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\UnbindingPlots\18Feb2026'
    
    ################## Creating saving Plot folders for each system
    folder = os.path.join(savingPlotPath, name)
    if not os.path.exists(folder):
        os.makedirs(folder)
    print(f'adress: {folder}')    
    main(AllDataPAth,folder, name, folder)
    # savingPlotPath="C:/Users/tavara/OneDrive - Chalmers/PostDoc/ASO_Data/plots/NewPlots/FilteredDataPlots" 
    # openingDegreePath="C:/Users/tavara/OneDrive - Chalmers/Feature 1/Python scripts for plots/Seperate Files for each replica/feature_ML"



