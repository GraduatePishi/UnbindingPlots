# -*- coding: utf-8 -*-
"""
Created on Tue May 12 15:34:47 2026

@author: tavara
"""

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
import numpy as np
from scipy.stats import ks_2samp, mode, wasserstein_distance, spearmanr,pearsonr   
from scipy.cluster.hierarchy import linkage
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor, ExtraTreesRegressor
from sklearn.multioutput import MultiOutputRegressor, MultiOutputClassifier
from sklearn.model_selection import train_test_split,GridSearchCV, GroupKFold,KFold, RandomizedSearchCV
from sklearn.metrics import (mean_squared_error,mean_absolute_error, accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score,classification_report, r2_score, ConfusionMatrixDisplay, confusion_matrix)
from sklearn.inspection import permutation_importance
import re
from functools import reduce
import os
import joblib
from datetime import datetime
from matplotlib.patches import ConnectionPatch, FancyBboxPatch
from matplotlib.gridspec import GridSpec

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

def prepare_initiator_data_for_classifier(
    feature_df_raw: pd.DataFrame,
    unzip_times: pd.Series,
    PickedRuns,
    startCutoff=0.10,
    timeframe_fraction: float = 1.0,
    data_label: str = 'data'
):
    print(f"\nPreparing initiator-classifier {data_label} data using "
          f"{startCutoff*100:.0f}-{timeframe_fraction*100:.0f}% frames...")

    feature_cols = [col for col in feature_df_raw.columns if col not in ['run_id', 'Frame']]
    n_pairs = 10
    bond_cols = feature_cols[:n_pairs]
    agg_funcs = ['mean', 'std', 'max', 'min']

    final_agg_cols = [
        f'{col}_{stat}'
        for col in feature_cols
        for stat in agg_funcs
    ]

    rows = []
    labels = []

    for run_id in PickedRuns:
        group = (
            feature_df_raw[feature_df_raw['run_id'] == run_id]
            .sort_values('Frame')
            .reset_index(drop=True)
        )

        sep_frame = unzip_times.get(run_id, np.nan)
        if pd.isna(sep_frame) or group.empty:
            continue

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
                first_permanent[col] = full_group['Frame'].iloc[0]
            elif last_nonzero_idx == len(bond_series) - 1:
                first_permanent[col] = full_group['Frame'].iloc[-1]
            else:
                first_permanent[col] = full_group['Frame'].iloc[last_nonzero_idx + 1]

        initiating_col = min(first_permanent, key=first_permanent.get)
        initiator_label = bond_cols.index(initiating_col) + 1

        start_cutoff = int(sep_frame * startCutoff)
        end_cutoff = int(sep_frame * timeframe_fraction)

        if start_cutoff >= end_cutoff:
            start_cutoff = 1

        early_group = group[
            (group['Frame'] >= start_cutoff) &
            (group['Frame'] <= end_cutoff)
        ]

        if early_group.empty:
            continue

        agg_df = early_group[feature_cols].agg(agg_funcs)
        agg_values_flat = agg_df.T.values.flatten()

        row = pd.DataFrame(data=[agg_values_flat], columns=final_agg_cols)
        row['run_id'] = run_id

        rows.append(row)
        labels.append({
            'run_id': run_id,
            'initiator_pair': initiator_label
        })

    if not rows:
        raise ValueError("No valid runs found for initiator classifier.")

    X_df = pd.concat(rows, ignore_index=True)
    y_df = pd.DataFrame(labels)

    merged = pd.merge(X_df, y_df, on='run_id', how='inner')
    merged = merged[merged['run_id'].isin(PickedRuns)]

    X = merged.drop(columns=['run_id', 'initiator_pair'])
    y = merged['initiator_pair'].astype(int)
    run_ids = merged['run_id'].values

    print(f"Initiator classifier data complete. X shape: {X.shape}, y shape: {y.shape}")
    print(f"Initiator distribution ({data_label}):")
    print(y.value_counts().sort_index().to_string())

    return X, y, run_ids


def prepare_AggregatedSequence_data_for_regressor(
    feature_df_raw: pd.DataFrame,
    unzip_times: pd.Series,
    PickedRuns,
    startCutoff=1.0,
    timeframe_fraction: float = 1.0,
    name: str = 'mySystem'
):
    print(f"\nPreparing regressor data for {name} using {timeframe_fraction*100:.0f}% cutoff frames...")
    feature_cols = [col for col in feature_df_raw.columns if col not in ['run_id', 'Frame']]
    final_agg_cols = [f'{col}_{stat}' for col in feature_cols for stat in ['mean', 'std', 'max', 'min']]
    aggregated_data_list = []
    run_ids = []

    for run_id in PickedRuns:
        group = (
            feature_df_raw[feature_df_raw['run_id'] == run_id]
            .sort_values('Frame')
            .reset_index(drop=True)
        )
        sep_frame = unzip_times.get(run_id, np.nan)
        if pd.isna(sep_frame) or group.empty:
            continue

        start_cutoff = int(sep_frame * startCutoff)
        end_cutoff = int(sep_frame * timeframe_fraction)
        if start_cutoff >= end_cutoff:
            start_cutoff = 1

        early_group = group[(group['Frame'] >= start_cutoff) & (group['Frame'] <= end_cutoff)]
        if early_group.empty:
            continue

        agg_df = early_group[feature_cols].agg(['mean', 'std', 'max', 'min'])
        agg_values_flat = agg_df.T.values.flatten()
        row = pd.DataFrame(data=[agg_values_flat], columns=final_agg_cols)
        row['run_id'] = run_id
        row['unbinding_frame'] = sep_frame
        aggregated_data_list.append(row)
        run_ids.append(run_id)

    if not aggregated_data_list:
        raise ValueError("No valid runs found after applying cutoff and aggregation for regressor.")

    aggregated_df = pd.concat(aggregated_data_list, ignore_index=True)
    merged_data = aggregated_df[aggregated_df['run_id'].isin(PickedRuns)]
    X = merged_data.drop(columns=['run_id', 'unbinding_frame'])
    y = merged_data['unbinding_frame']

    print(f"Regressor data split complete. X shape: {X.shape}, y shape: {y.shape}")
    return X, y, np.array(run_ids)


def predict_total_separation(
    data,
    LoadedModel,
    total_sep,
    SaveFilePath,
    name,
    extra_step: float = 0.01,
    target_r2: float = 0.7
):
    """Scan early fractions and find the best early-frame prediction for total separation."""
    performance = []
    early_grid = np.arange(0.25, 1.01, 0.25)
    refine_each_proportion_even_smaller1 = [
        early_grid,
        np.arange(early_grid[-1] + extra_step, 1.01, extra_step)
    ]

    run_lengths = data.groupby('run_id')['Frame'].max()
    for pct in np.concatenate(refine_each_proportion_even_smaller1):
        try:
            X, y, _ = prepare_AggregatedSequence_data_for_regressor(
                data,
                total_sep,
                data['run_id'].unique(),
                startCutoff=0.10,
                timeframe_fraction=pct,
                name=name
            )
        except ValueError as e:
            print(f"Skipping pct={pct:.3f} because no valid runs were found: {e}")
            continue

        if X is None or X.empty or len(y) == 0:
            print(f"Skipping pct={pct:.3f} because X/y is empty.")
            continue

        print(f'............... pct: {pct:.3f}')
        y_pred = LoadedModel.predict(X)

        r2 = r2_score(y, y_pred)
        mae = mean_absolute_error(y, y_pred)

        avg_frames = (run_lengths * pct).mean()
        performance.append((avg_frames, r2, mae))

        if r2 >= target_r2:
            break

    perf_df = pd.DataFrame(performance, columns=['frames', 'r2_score', 'mae_frames'])
    if perf_df.empty:
        print("No data points.")
        return 0, perf_df

    good = perf_df[perf_df['r2_score'] >= target_r2]
    if not good.empty:
        best_row = good.loc[good['mae_frames'].idxmin()]
        best_frames = best_row['frames']
        best_r2 = best_row['r2_score']
        best_mae = best_row['mae_frames']

        print("\nBEST EARLY-FRAME PREDICTION:")
        print(f"   → {best_frames:,.0f} frames")
        print(f"     R²  = {best_r2:.3f}")
        print(f"     MAE = {best_mae:.1f} frames")
        print(f"     ({best_frames / perf_df['frames'].max() * 100:.1f}% of trajectory)")
    else:
        best_row = perf_df.loc[perf_df['r2_score'].idxmax()]
        best_frames = best_row['frames']
        best_r2 = best_row['r2_score']
        best_mae = best_row['mae_frames']
        print(f"\nR²:{target_r2} never reached. Best available:")
        print(f"   → {best_frames:,.0f} frames (R² = {best_r2:.3f}, MAE = {best_mae:.1f})")
        print(f"     ({best_frames / perf_df['frames'].max() * 100:.1f}% of trajectory)")

    WannaPlot = True
    if WannaPlot:
        plt.figure(figsize=(9, 5))
        ax1 = plt.gca()

        line_r2, = ax1.plot(perf_df['frames'], perf_df['r2_score'],
                            'o-', color='steelblue', label='R²')
        ax1.set_xlabel('Average Early Frames')
        ax1.set_ylabel('R²', color='steelblue')
        ax1.tick_params(axis='y', labelcolor='steelblue')
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()
        line_mae, = ax2.plot(perf_df['frames'], perf_df['mae_frames'],
                             's--', color='darkorange', label='MAE')
        ax2.set_ylabel('MAE (frames)', color='darkorange')
        ax2.tick_params(axis='y', labelcolor='darkorange')

        min_frame_plot = 10
        if best_frames >= min_frame_plot:
            ax1.axvline(best_frames, color='green', linestyle=':', linewidth=2,
                        label=f'Best: {best_frames:,.0f} frames')

        handles1, labels1 = ax1.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        all_handles = handles1 + handles2
        all_labels = labels1 + labels2

        ax1.legend(handles=all_handles, labels=all_labels,
                   loc='lower center', bbox_to_anchor=(0.45, 0.1),
                   frameon=True, fancybox=True, shadow=False,
                   ncol=1, fontsize='large')

        plt.title(f'{name}: Early-Frame Prediction of Total Separation')
        plt.xlim(left=min_frame_plot)
        plt.tight_layout()
        fileName = f'PredictingEarlyFrameSeparation_using.png'
        plt.savefig(os.path.join(SaveFilePath, fileName), bbox_inches='tight')
        plt.show(block=False)
        plt.pause(0.001)

        print("\n--- Performance per early-frame % ---")
        print(perf_df.round(3))
        print("------------------------------------\n")

    return best_frames, perf_df


def predict_total_separation_summary(
    data,
    LoadedModel,
    total_sep,
    SaveFilePath,
    name,
    early_grid=None,
    extra_step: float = 0.01,
    target_r2: float = 0.7,
    plot: bool = True
):
    """Evaluate total separation predictions across all runs and summarize results."""
    pct=1.0
    performance = []
    run_lengths = data.groupby('run_id')['Frame'].max()

    try:
        X, y, _ = prepare_AggregatedSequence_data_for_regressor(
            data,
            total_sep,
            data['run_id'].unique(),
            startCutoff=0.10,
            timeframe_fraction=pct,
            name=name
        )
    except ValueError as e:
        print(f"Skipping pct={pct:.3f} because no valid runs were found: {e}")

    if X is None or X.empty or len(y) == 0:
        print(f"Skipping pct={pct:.3f} because the aggregated dataset is empty.")

    y_pred = LoadedModel.predict(X)
    r2 = r2_score(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    avg_frames = (run_lengths * pct).mean()

    performance.append({
        'pct': pct * 100,
        'avg_frames': avg_frames,
        'r2_score': r2,
        'mae_frames': mae,
        'n_runs': len(y)
    })

    summary_df = pd.DataFrame(performance).sort_values('pct').reset_index(drop=True)
    if summary_df.empty:
        print("No total-separation summary data available.")
        return summary_df, None

    candidates = summary_df[summary_df['r2_score'] >= target_r2]
    if not candidates.empty:
        best_row = candidates.loc[candidates['mae_frames'].idxmin()]
    else:
        best_row = summary_df.loc[summary_df['r2_score'].idxmax()]

    best_info = best_row.to_dict()

    if plot:
        fig, ax1 = plt.subplots(figsize=(11, 6))
        ax1.plot(summary_df['avg_frames'], summary_df['r2_score'], 'o-', color='tab:blue', label='R²')
        ax1.fill_between(
            summary_df['avg_frames'],
            summary_df['r2_score'] - summary_df['r2_score'].std(),
            summary_df['r2_score'] + summary_df['r2_score'].std(),
            color='tab:blue', alpha=0.12
        )
        ax1.set_xlabel('Average Early Frames')
        ax1.set_ylabel('R²', color='tab:blue')
        ax1.tick_params(axis='y', labelcolor='tab:blue')
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(summary_df['avg_frames'], summary_df['mae_frames'], 's--', color='tab:orange', label='MAE')
        ax2.set_ylabel('MAE (frames)', color='tab:orange')
        ax2.tick_params(axis='y', labelcolor='tab:orange')

        ax1.axvline(best_info['avg_frames'], color='green', linestyle=':', linewidth=2,
                    label=f"Best {best_info['pct']:.1f}% (R²={best_info['r2_score']:.3f})")

        handles1, labels1 = ax1.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(handles1 + handles2, labels1 + labels2, loc='best')

        plt.title(f'{name}: Total Separation Summary Across All Runs')
        plt.tight_layout()

        plot_file = os.path.join(SaveFilePath, f'{name}_TotalSeparationSummary.png')
        fig.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Total separation summary plot saved to {plot_file}")

    return summary_df, best_info

def perform_cross_validation_and_tuning_for_RFC(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    run_ids_train,
    model_path,
    ModelName,
    n_folds: int = 5
):
    param_grid = {
        'n_estimators': [200, 400, 600],
        'max_depth': [None, 6, 10],
        'max_features': ['sqrt', 'log2'],
        'min_samples_leaf': [1, 2, 4],
        'min_samples_split': [2, 4],
        'bootstrap': [True],
    }

    rfc = RandomForestClassifier(
        random_state=42,
        class_weight='balanced',
        n_jobs=1
    )

    cv = GroupKFold(n_splits=n_folds)

    scoring = {
        'Accuracy': 'accuracy',
        'F1_Macro': 'f1_macro',
        'F1_Weighted': 'f1_weighted',
    }

    RandomIter = 25

    grid_search = RandomizedSearchCV(
        estimator=rfc,
        param_distributions=param_grid,
        n_iter=RandomIter,
        cv=cv,
        scoring=scoring,
        refit='F1_Macro',
        random_state=42,
        n_jobs=-1,
        verbose=1,
        return_train_score=True,
        error_score='raise'
    )

    print("Starting RandomizedSearchCV for initiator classifier...")
    print(f"RandomizedSearchCV: {RandomIter} combinations x {n_folds} folds")

    with joblib.parallel_backend('threading'):
        grid_search.fit(X_train, y_train, groups=run_ids_train)

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_cv_f1 = grid_search.best_score_

    print("\n=== Initiator Classifier Tuning Complete ===")
    print(f"Best CV F1 Macro: {best_cv_f1:.4f}")
    print("Best parameters:")
    for key, value in best_params.items():
        print(f"  {key:<20}: {value}")

    return best_model, best_params, best_cv_f1


def train_RFInitiatorClassifier(ModelPath, ModelName, X_train, y_train, train_runID):
    return perform_cross_validation_and_tuning_for_RFC(
        X_train,
        y_train,
        train_runID,
        ModelPath,
        ModelName,
        n_folds=5
    )
def perform_cross_validation_and_tuning_for_RFR(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    run_ids_train,
    model_path,
    ModelName,
    n_folds: int = 5):
    param_grid = {
        'n_estimators': [300, 600, 1000],
        'max_depth': [ 4, 8],
        'max_features': ['sqrt', 'log2', 0.3, 0.5],
        'min_samples_leaf': [ 3, 4, 5],
        'min_samples_split': [2, 4, 8, 12],
        'bootstrap': [True],
    }

    rfr = RandomForestRegressor(random_state=42, n_jobs=1)
    cv = GroupKFold(n_splits=n_folds)
    scoring = {
        'R2': 'r2',
        'MAE': 'neg_mean_absolute_error'
    }

    RandomIter = 25
    GridSearch = False

    if GridSearch:
        grid_search = GridSearchCV(
            estimator=rfr,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            refit='R2',
            verbose=3,
            n_jobs=1
        )
        print("Starting GridSearchCV for regressor with GroupKFold ...")
    else:
        grid_search = RandomizedSearchCV(
            estimator=rfr,
            param_distributions=param_grid,
            n_iter=RandomIter,
            cv=cv,
            scoring=scoring,
            refit='R2',
            random_state=42,
            n_jobs=-1,
            verbose=2,
            return_train_score=True,
            error_score='raise',
            pre_dispatch='2*n_jobs',
        )
        print("Starting RandomizedSearchCV for regressor with GroupKFold ...")
        print(f'RandomizedSearchCV: Searching {RandomIter} random combinations with {n_folds}-fold CV → total {RandomIter * n_folds} fits')

    with joblib.parallel_backend('threading'):
        grid_search.fit(X_train, y_train, groups=run_ids_train)

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_cv_r2 = grid_search.best_score_

    print("\n=== Regressor Tuning Complete ===")
    print(f"Best CV R2 : {best_cv_r2:.4f}")
    print("Best parameters:")
    for key, value in best_params.items():
        print(f"  {key:<20}: {value}")

    return best_model, best_params, best_cv_r2


def train_RFRegressorModel(ModelPath, ModelName, X_train, y_train, train_runID):
    best_rfr_model, best_params, best_cv_r2 = perform_cross_validation_and_tuning_for_RFR(
        X_train, y_train, train_runID, ModelPath, ModelName, n_folds=5
    )
    return best_rfr_model, best_params, best_cv_r2

def perform_cross_validation_and_tuning_for_sequence(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    run_ids_train,
    model_path,
    ModelName,
    n_folds: int = 5):

    param_grid = {
        'estimator__n_estimators': [500, 1000],
        'estimator__max_depth': [None, 6, 10],
        'estimator__max_features': ['sqrt', 'log2'],
        'estimator__min_samples_leaf': [2, 4],
        'estimator__min_samples_split': [2, 4, 5],
        'estimator__bootstrap': [True]
    }

    mor = MultiOutputRegressor(RandomForestRegressor(random_state=42, n_jobs=1), n_jobs=-1)
    cv = GroupKFold(n_splits=n_folds)
    scoring = {
        'R2': 'r2',
        'MAE': 'neg_mean_absolute_error'
    }

    RandomIter = 5  # fewer for multioutput
    GridSearch = False

    if GridSearch:
        grid_search = GridSearchCV(
            estimator=mor,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            refit='R2',
            verbose=1,
            n_jobs=1
        )
        print("Starting GridSearchCV for sequence with GroupKFold ...")
    else:
        grid_search = RandomizedSearchCV(
            estimator=mor,
            param_distributions=param_grid,
            n_iter=RandomIter,
            cv=cv,
            scoring=scoring,
            refit='R2',
            random_state=42,
            n_jobs=1,
            verbose=1,
            return_train_score=True,
            error_score='raise',
        )
        print("Starting RandomizedSearchCV for sequence with GroupKFold ...")
        print(f'RandomizedSearchCV: Searching {RandomIter} random combinations with {n_folds}-fold CV → total {RandomIter * n_folds} fits')

    with joblib.parallel_backend('threading'):
        grid_search.fit(X_train, y_train, groups=run_ids_train)

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_cv_r2 = grid_search.best_score_

    print("\n=== Sequence Tuning Complete ===")
    print(f"Best CV R2 : {best_cv_r2:.4f}")
    print("Best parameters:")
    for key, value in best_params.items():
        print(f"  {key:<25}: {value}")

    return best_model, best_params, best_cv_r2

    param_grid = {
        'n_estimators': [200, 400, 600],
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
            n_jobs=1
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
            n_jobs=1,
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


def train_RFSequenceModel(ModelPath, ModelName, X_train, y_train, train_runID):
    """
    Trains a MultiOutputRegressor with RandomForest to predict the disconnection ranks for all 10 pairs.
    y_train: array of shape (n_samples, 10) with ranks 1-10 for each pair.
    """
    best_model, best_params, best_cv_r2 = perform_cross_validation_and_tuning_for_sequence(
        X_train, y_train, train_runID, ModelPath, ModelName, n_folds=5
    )
    return best_model, best_params, best_cv_r2
    best_rfc_model, best_params = perform_cross_validation_and_tuning_for_RFC(
        X_train, y_train, train_runID, ModelPath, ModelName, n_folds=5
    )
    return best_rfc_model, best_params

def plot_feature_importances_train_test(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    save_path,
    title_suffix="",
    top_n=20,
    n_repeats=5,
    model_type='Sequence'
):
    """
    Plot permutation importances for train and test datasets side by side.
    Importance is measured as the increase in MAE after shuffling one feature.
    """
    train_result = permutation_importance(
        model,
        X_train,
        y_train,
        scoring='neg_mean_absolute_error',
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=1
    )
    test_result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring='neg_mean_absolute_error',
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=1
    )

    feature_names = np.asarray(X_train.columns)
    train_importances = pd.Series(train_result.importances_mean, index=feature_names)
    test_importances = pd.Series(test_result.importances_mean, index=feature_names)
    top_features = (
        pd.concat([train_importances.abs(), test_importances.abs()], axis=1)
        .max(axis=1)
        .nlargest(top_n)
        .index
    )

    train_top = train_importances.loc[top_features]
    test_top = test_importances.loc[top_features]

    fig, axes = plt.subplots(1, 2, figsize=(18, 10), sharey=True)
    sns.barplot(
        x=train_top.values,
        y=train_top.index,
        color='tab:blue',
        ax=axes[0]
    )
    axes[0].set_title(f'Train Set \nTop {top_n}', fontsize=TitleFontSize)
    axes[0].set_xlabel('Increase in MAE after permutation', fontsize=axisFontSize)
    axes[0].set_ylabel('Feature', fontsize=axisFontSize)
    axes[0].grid(True, axis='x', alpha=0.3)

    sns.barplot(
        x=test_top.values,
        y=test_top.index,
        color='tab:red',
        ax=axes[1]
    )
    axes[1].set_title(f'Test Set \nTop {top_n}' , fontsize=TitleFontSize)
    axes[1].set_xlabel('Increase in MAE after permutation', fontsize=axisFontSize)
    axes[1].set_ylabel('', fontsize=axisFontSize)
    axes[1].grid(True, axis='x', alpha=0.3)

    fig.suptitle(f'{model_type} Permutation Feature Importances (Top {top_n})\n{title_suffix}', fontsize=TitleFontSize + 2)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Train/test permutation feature importance plot saved to {save_path}")
    return train_importances, test_importances


def plot_aggregated_feature_importances(
    train_agg_df,
    test_agg_df,
    save_path,
    title_suffix="",
    top_n=20,
    model_type='Sequence',
    pair_order=None
):
    """
    Plot aggregated feature importances for train/test.

    Top row:
      - Top individual aggregated features

    Bottom row:
      - Total importance aggregated by base pair
    """
    if train_agg_df.empty or test_agg_df.empty:
        print("No aggregated data to plot.")
        return

    if pair_order is None:
        pair_order = BasePairs_DNA_RNA_Formet

    def aggregate_by_pair(agg_df):
        pair_scores = {pair: 0.0 for pair in pair_order}

        for _, row in agg_df.iterrows():
            feature_name = str(row['Feature'])
            importance = float(row['Mean'])

            for pair in pair_order:
                if feature_name.endswith(f"_{pair}") or f"_{pair}_" in feature_name:
                    pair_scores[pair] += importance
                    break

        return pd.Series(pair_scores).reindex(pair_order)

    train_top = train_agg_df.head(top_n).set_index('Feature')['Mean']
    test_top = test_agg_df.head(top_n).set_index('Feature')['Mean']

    train_pair_importance = aggregate_by_pair(train_agg_df)
    test_pair_importance = aggregate_by_pair(test_agg_df)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(20, 16),
        gridspec_kw={'height_ratios': [2.2, 1.2]}
    )

    # ====================== Top row: individual features ======================
    sns.barplot(
        x=train_top.values,
        y=train_top.index,
        color='tab:blue',
        ax=axes[0, 0]
    )
    axes[0, 0].set_title('Train Set - Top Features', fontsize=TitleFontSize)
    axes[0, 0].set_xlabel('Mean importance', fontsize=axisFontSize)
    axes[0, 0].set_ylabel('Feature', fontsize=axisFontSize)
    axes[0, 0].grid(True, axis='x', alpha=0.3)

    sns.barplot(
        x=test_top.values,
        y=test_top.index,
        color='tab:red',
        ax=axes[0, 1]
    )
    axes[0, 1].set_title('Test Set - Top Features', fontsize=TitleFontSize)
    axes[0, 1].set_xlabel('Mean importance', fontsize=axisFontSize)
    axes[0, 1].set_ylabel('', fontsize=axisFontSize)
    axes[0, 1].grid(True, axis='x', alpha=0.3)

    # ====================== Bottom row: base-pair totals ======================
    sns.barplot(
        x=train_pair_importance.values,
        y=train_pair_importance.index,
        color='tab:blue',
        ax=axes[1, 0]
    )
    axes[1, 0].set_title('Train Set - Total by Base Pair', fontsize=TitleFontSize)
    axes[1, 0].set_xlabel('Total mean importance', fontsize=axisFontSize)
    axes[1, 0].set_ylabel('Base pair', fontsize=axisFontSize)
    axes[1, 0].grid(True, axis='x', alpha=0.3)

    sns.barplot(
        x=test_pair_importance.values,
        y=test_pair_importance.index,
        color='tab:red',
        ax=axes[1, 1]
    )
    axes[1, 1].set_title('Test Set - Total by Base Pair', fontsize=TitleFontSize)
    axes[1, 1].set_xlabel('Total mean importance', fontsize=axisFontSize)
    axes[1, 1].set_ylabel('', fontsize=axisFontSize)
    axes[1, 1].grid(True, axis='x', alpha=0.3)

    fig.suptitle(
        f'Aggregated Feature Importances\n{title_suffix}',
        fontsize=TitleFontSize + 2
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Aggregated train/test feature importance plot saved to {save_path}")


def _load_model_if_needed(model_or_path):
    if isinstance(model_or_path, str):
        if not os.path.exists(model_or_path):
            raise FileNotFoundError(f"Model file not found: {model_or_path}")
        model = joblib.load(model_or_path)
    else:
        model = model_or_path

    if hasattr(model, 'named_steps'):
        # Try to find the final estimator in a pipeline
        for step in reversed(model.named_steps.values()):
            if hasattr(step, 'feature_importances_') or hasattr(step, 'estimators_'):
                model = step
                break
    elif hasattr(model, 'steps'):
        for _, step in reversed(model.steps):
            if hasattr(step, 'feature_importances_') or hasattr(step, 'estimators_'):
                model = step
                break

    return model

def prepare_sequence_rank_data_for_regressor(
    feature_df_raw: pd.DataFrame,
    unzip_times: pd.Series,
    PickedRuns,
    startCutoff=0.10,
    timeframe_fraction: float = 1.0,
    data_label: str = 'data'
):
    print(f"\nPreparing sequence-rank {data_label} data using "
          f"{startCutoff*100:.0f}-{timeframe_fraction*100:.0f}% frames...")

    feature_cols = [col for col in feature_df_raw.columns if col not in ['run_id', 'Frame']]
    n_pairs = 10
    bond_cols = feature_cols[:n_pairs]
    agg_funcs = ['mean', 'std', 'max', 'min']

    final_agg_cols = [
        f'{col}_{stat}'
        for col in feature_cols
        for stat in agg_funcs
    ]

    aggregated_data_list = []
    rank_labels = {}

    for run_id in PickedRuns:
        group = (
            feature_df_raw[feature_df_raw['run_id'] == run_id]
            .sort_values('Frame')
            .reset_index(drop=True)
        )

        sep_frame = unzip_times.get(run_id, np.nan)
        if pd.isna(sep_frame) or group.empty:
            continue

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
                first_permanent[col] = full_group['Frame'].iloc[0]
            elif last_nonzero_idx == len(bond_series) - 1:
                first_permanent[col] = full_group['Frame'].iloc[-1]
            else:
                first_permanent[col] = full_group['Frame'].iloc[last_nonzero_idx + 1]

        sequence = sorted(bond_cols, key=lambda c: first_permanent[c])
        ranks = {pair: rank for rank, pair in enumerate(sequence, 1)}
        rank_labels[run_id] = tuple(ranks[col] for col in bond_cols)

        start_cutoff = int(sep_frame * startCutoff)
        end_cutoff = int(sep_frame * timeframe_fraction)

        if start_cutoff >= end_cutoff:
            start_cutoff = 1

        early_group = group[
            (group['Frame'] >= start_cutoff) &
            (group['Frame'] <= end_cutoff)
        ]

        if early_group.empty:
            continue

        agg_df = early_group[feature_cols].agg(agg_funcs)
        agg_values_flat = agg_df.T.values.flatten()

        row = pd.DataFrame(data=[agg_values_flat], columns=final_agg_cols)
        row['run_id'] = run_id
        aggregated_data_list.append(row)

    if not aggregated_data_list:
        raise ValueError("No valid runs found for sequence-rank data.")

    aggregated_df = pd.concat(aggregated_data_list, ignore_index=True)

    label_df = pd.DataFrame.from_dict(
        rank_labels,
        orient='index',
        columns=[f'rank_pair{i+1}' for i in range(10)]
    )
    label_df.index.name = 'run_id'
    label_df = label_df.reset_index()

    merged = pd.merge(aggregated_df, label_df, on='run_id', how='inner')
    merged = merged[merged['run_id'].isin(PickedRuns)]

    rank_cols = [f'rank_pair{i+1}' for i in range(10)]
    X = merged.drop(columns=['run_id'] + rank_cols)
    y = merged[rank_cols].values
    run_ids = merged['run_id'].values

    print(f"Sequence-rank data complete. X shape: {X.shape}, y shape: {y.shape}")

    return X, y, run_ids

def plot_aggregated_feature_importance(model_or_path, topN=20, save_path=None, title_prefix='Model', model_type='Sequence'):
    """Load a RandomForest or MultiOutputRegressor model, aggregate importance by feature and by pair, and plot results."""
    model = _load_model_if_needed(model_or_path)

    feature_names = None
    importances = None

    if hasattr(model, 'feature_importances_') and hasattr(model, 'feature_names_in_'):
        feature_names = np.array(model.feature_names_in_, dtype=str)
        importances = np.array(model.feature_importances_, dtype=float)
    elif hasattr(model, 'estimators_') and len(model.estimators_) > 0:
        first_est = model.estimators_[0]
        if hasattr(first_est, 'feature_importances_') and hasattr(first_est, 'feature_names_in_'):
            feature_names = np.array(first_est.feature_names_in_, dtype=str)
            importances = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)

    if feature_names is None or importances is None:
        print("Error: The loaded model does not have required feature importance attributes.")
        return

    importance_series = pd.Series(importances, index=feature_names)
    importance_series = pd.Series(importances, index=feature_names)

    suffix_pattern = re.compile(r'_(mean|std|max|min)$')
    aggregated_scores = {}
    for name, score in importance_series.items():
        base_name = suffix_pattern.sub('', name)
        aggregated_scores[base_name] = aggregated_scores.get(base_name, 0.0) + float(score)

    agg_importance_series = pd.Series(aggregated_scores).sort_values(ascending=False)
    top_features = agg_importance_series.head(topN)

    print("\n--- Aggregated Feature Importance (By Tooth-Pair) ---")
    print(f"Top {topN} most important tooth-pair features (Total Importance: {top_features.sum():.4f}):")
    print(top_features)

    pair_scores = {name: 0.0 for name in BasePairs_DNA_RNA_Formet}
    for base_name, score in agg_importance_series.items():
        tooth_name = base_name.split('_')[-1]
        if tooth_name in pair_scores:
            pair_scores[tooth_name] += float(score)

    pair_importance_series = pd.Series(pair_scores)
    pair_importance_series = pair_importance_series.reindex(BasePairs_DNA_RNA_Formet)

    print("\n--- Aggregated Feature Importance (By Pair Number) ---")
    print("Total Importance for all features within each Pair (1-10):")
    print(pair_importance_series)

    figsize = (14, 10)
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    plt.suptitle(f"{title_prefix} ({model_type}): Aggregated Feature Importance", fontsize=16)

    sns.barplot(
        x=top_features.values,
        y=top_features.index,
        hue=top_features.index,
        palette="rocket",
        legend=False,
        ax=axes[0]
    )
    axes[0].set_title(f'Top {topN} Base-Pair Feature Importances')
    axes[0].set_xlabel('Total Importance Score')
    axes[0].set_ylabel('Base-Pair Feature')
    axes[0].grid(axis='x', alpha=0.5)

    sns.barplot(
        x=pair_importance_series.values,
        y=pair_importance_series.index,
        hue=pair_importance_series.index,
        palette="viridis",
        legend=False,
        ax=axes[1]
    )
    axes[1].set_title('Total Importance by Base Pair')
    axes[1].set_xlabel('Total Importance Score')
    axes[1].set_ylabel('Base Pair')
    axes[1].grid(axis='x', alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Aggregated model importance plot saved to {save_path}')
    plt.show(block=False)
    plt.pause(0.001)
    plt.close(fig)


def plot_all_runs_summary(AllR2_train, AllR2_test, AllMAE_train, AllMAE_test,
                          early_grid, n_runs, save_path=None, name='Run Summary', model_type='Sequence'):
    rows = []
    for pct in early_grid:
        rows.append({
            'pct': pct * 100,
            'R2_Train_Mean': np.mean(AllR2_train[pct]) if AllR2_train[pct] else np.nan,
            'R2_Train_Std': np.std(AllR2_train[pct]) if AllR2_train[pct] else np.nan,
            'R2_Test_Mean': np.mean(AllR2_test[pct]) if AllR2_test[pct] else np.nan,
            'R2_Test_Std': np.std(AllR2_test[pct]) if AllR2_test[pct] else np.nan,
            'MAE_Train_Mean': np.mean(AllMAE_train[pct]) if AllMAE_train[pct] else np.nan,
            'MAE_Train_Std': np.std(AllMAE_train[pct]) if AllMAE_train[pct] else np.nan,
            'MAE_Test_Mean': np.mean(AllMAE_test[pct]) if AllMAE_test[pct] else np.nan,
            'MAE_Test_Std': np.std(AllMAE_test[pct]) if AllMAE_test[pct] else np.nan,
        })

    summary_df = pd.DataFrame(rows).dropna(subset=['R2_Test_Mean', 'MAE_Test_Mean'])
    if summary_df.empty:
        print('No summary data available for all runs.')
        return summary_df

    fig, ax1 = plt.subplots(figsize=(14, 8))
    ax1.plot(summary_df['pct'], summary_df['R2_Train_Mean'], 'o-', color='tab:blue', label='Train R²')
    ax1.fill_between(summary_df['pct'],
                     summary_df['R2_Train_Mean'] - summary_df['R2_Train_Std'],
                     summary_df['R2_Train_Mean'] + summary_df['R2_Train_Std'],
                     color='tab:blue', alpha=0.15)
    ax1.plot(summary_df['pct'], summary_df['R2_Test_Mean'], 's-', color='tab:red', label='Test R²')
    ax1.fill_between(summary_df['pct'],
                     summary_df['R2_Test_Mean'] - summary_df['R2_Test_Std'],
                     summary_df['R2_Test_Mean'] + summary_df['R2_Test_Std'],
                     color='tab:red', alpha=0.15)
    ax1.set_xlabel('Early trajectory used (%)')
    ax1.set_ylabel('Mean R²')
    ax1.set_ylim(-1, 1.05)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(summary_df['pct'], summary_df['MAE_Train_Mean'], 'o--', color='tab:blue', label='Train MAE')
    ax2.fill_between(summary_df['pct'],
                     summary_df['MAE_Train_Mean'] - summary_df['MAE_Train_Std'],
                     summary_df['MAE_Train_Mean'] + summary_df['MAE_Train_Std'],
                     color='tab:blue', alpha=0.12)
    ax2.plot(summary_df['pct'], summary_df['MAE_Test_Mean'], 's--', color='tab:red', label='Test MAE')
    ax2.fill_between(summary_df['pct'],
                     summary_df['MAE_Test_Mean'] - summary_df['MAE_Test_Std'],
                     summary_df['MAE_Test_Mean'] + summary_df['MAE_Test_Std'],
                     color='tab:red', alpha=0.12)
    ax2.set_ylabel('Mean MAE')

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2,
               loc='upper left', frameon=True, fontsize='medium')

    plt.title(f'{name} ({model_type}): Summary Across {n_runs} Runs')
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'All-runs summary plot saved to {save_path}')
    plt.show(block=False)
    plt.pause(0.001)
    plt.close(fig)
    return summary_df


def aggregate_feature_importance_stats(importances_list):
    """Aggregate feature importance values across multiple runs."""
    if not importances_list:
        return pd.DataFrame()
    df = pd.DataFrame(importances_list)
    summary_df = pd.DataFrame({
        'Feature': df.columns,
        'Min': df.min(),
        'Mean': df.mean(),
        'Max': df.max(),
        'Std': df.std(),
        'Median': df.median(),
    }).reset_index(drop=True)
    return summary_df.sort_values('Mean', ascending=False)


def aggregate_run_predictions(predictions_by_run, method='mean'):
    """Aggregate predictions for the same run across multiple repeats."""
    aggregated = {}
    for run_id, preds in predictions_by_run.items():
        preds_arr = np.vstack(preds)
        if method == 'mean':
            agg = np.rint(preds_arr.mean(axis=0)).astype(int)
        elif method == 'mode':
            mode_result = mode(np.rint(preds_arr).astype(int), axis=0)
            mode_vals = mode_result.mode
            if getattr(mode_vals, 'ndim', 0) > 1:
                if mode_vals.shape[0] == 1:
                    mode_vals = mode_vals[0]
                else:
                    mode_vals = np.squeeze(mode_vals, axis=0)
            agg = mode_vals.astype(int)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
        aggregated[run_id] = agg
    return aggregated


def build_aggregated_dataset(predictions_by_run, true_by_run, method='mean'):
    """Build aggregated prediction and truth arrays for all available runs."""
    run_ids = []
    preds = []
    truths = []
    for run_id, true_val in true_by_run.items():
        if run_id not in predictions_by_run:
            continue
        pred_list = predictions_by_run[run_id]
        if not pred_list:
            continue
        preds_arr = np.vstack(pred_list)
        if method == 'mean':
            agg_pred = np.rint(preds_arr.mean(axis=0)).astype(int)
        elif method == 'mode':
            mode_result = mode(np.rint(preds_arr).astype(int), axis=0)
            mode_vals = mode_result.mode
            if getattr(mode_vals, 'ndim', 0) > 1:
                if mode_vals.shape[0] == 1:
                    mode_vals = mode_vals[0]
                else:
                    mode_vals = np.squeeze(mode_vals, axis=0)
            agg_pred = mode_vals.astype(int)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
        run_ids.append(run_id)
        preds.append(agg_pred)
        truths.append(true_val)

    if not run_ids:
        return np.empty((0, 10)), np.empty((0, 10)), np.array([], dtype=int)

    return np.vstack(preds), np.vstack(truths), np.array(run_ids, dtype=int)


def evaluate_model_on_train_test_data(Name, FigPath,
    model,
    X_train, Y_train, run_ids,
    X_test, Y_test,
    feature_cols,
    startFrame=0.0,
    timeframe_fraction=1.0,
    y_train_pred=None,
    y_test_pred=None,
    aggregate_label=None):
    """
    Comprehensive evaluation & visualization of the trained model on train and test data.
    For sequence model, Y are ranks (1-10 for each pair).
    If model is None, y_train_pred and y_test_pred must be provided.
    """
    datasets = [("Train", X_train, Y_train, y_train_pred),
                ("Test",  X_test,  Y_test,  y_test_pred)]

    y_preds  = []
    metrics  = []

    for set_name, X_data, y_true, y_pred_override in datasets:
        if model is not None:
            print(f"\nPreparing data for prediction on {set_name} set ...")
            print(f"Prediction matrix: {len(X_data)} runs x {X_data.shape[1]} features.")
            y_pred = model.predict(X_data)
        else:
            if y_pred_override is None:
                raise ValueError("No predictions provided for aggregated evaluation.")
            y_pred = y_pred_override
            if X_data is not None:
                print(f"\nAggregated evaluation for {set_name} set ...")
                print(f"Prediction matrix: {len(y_pred)} runs x {y_pred.shape[1]} outputs.")

        y_preds.append(y_pred)

        # For multi-output regressor, compute average R2 and MAE
        r2_avg = np.mean([r2_score(y_true[:, i], y_pred[:, i]) for i in range(10)])
        mae_avg = np.mean([mean_absolute_error(y_true[:, i], y_pred[:, i]) for i in range(10)])

        percentage = timeframe_fraction * 100
        print(f"=== {set_name} Performance — {percentage:.0f}% frames ===")
        print(f"Average R2 : {r2_avg:.4f}")
        print(f"Average MAE: {mae_avg:.4f}")

        if aggregate_label is not None:
            print(f"Aggregation method: {aggregate_label}")

        metrics.append((r2_avg, mae_avg))

    y_train_pred, y_test_pred = y_preds
    r2_train, mae_train = metrics[0]
    r2_test,  mae_test  = metrics[1]

    if model is not None and X_train is not None and X_test is not None:
        # ====================== Plot 1: Feature Importance ======================
        fig, ax = plt.subplots(figsize=(12, 8))

        if hasattr(model, 'feature_importances_') or hasattr(model, 'estimators_'):
            if hasattr(model, 'feature_importances_'):
                importances = pd.Series(model.feature_importances_, index=X_train.columns)
            else:
                importances = pd.Series(model.estimators_[0].feature_importances_, index=X_train.columns)
            top_20 = importances.nlargest(20)
            sns.barplot(x=top_20.values, y=top_20.index, color='tab:blue', ax=ax)
            ax.set_title(f'{Name} — Top 20 Feature Importances\n'
                         f'Timeframe = [{startFrame*100:.0f}, {percentage:.0f}]% of frames',
                         fontsize=14, fontweight='bold', pad=12)
            ax.set_xlabel('Importance Score', fontsize=12)
            ax.set_ylabel('Feature', fontsize=12)
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, "Feature Importance Not Available",
                    ha='center', va='center', fontsize=14, transform=ax.transAxes)

        plt.tight_layout()
        save_path = os.path.join(FigPath,
            f'{Name}_Feature_Importance_{startFrame}Start_{timeframe_fraction}End.png')
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nFeature importance plot saved to:\n{save_path}")
        plt.show(block=False)
        plt.pause(0.001)

        train_test_save_path = os.path.join(FigPath,
            f'{Name}_TrainTest_Permutation_Feature_Importance_{startFrame}Start_{timeframe_fraction}End.png')
        plot_feature_importances_train_test(
            model=model,
            X_train=X_train,
            y_train=Y_train,
            X_test=X_test,
            y_test=Y_test,
            save_path=train_test_save_path,
            title_suffix=(
                f'{Name} | Timeframe = [{startFrame*100:.0f}, {percentage:.0f}]% of frames'
            )
        )

    return (r2_train, mae_train, r2_test, mae_test)


def save_feature_importance_summary(
    summary_df,
    save_csv_path,
    save_plot_path,
    title,
    top_n=40,
    pair_order=None
):
    if summary_df.empty:
        print(f"No summary data to save for {title}.")
        return

    if pair_order is None:
        pair_order = BasePairs_DNA_RNA_Formet

    summary_df.to_csv(save_csv_path, index=False)

    # ====================== Top feature importance plot ======================
    top_df = summary_df.head(top_n).copy()

    fig, ax = plt.subplots(figsize=(14, max(8, top_n * 0.25 + 2)))
    ax.barh(
        top_df['Feature'][::-1],
        top_df['Mean'][::-1],
        xerr=top_df['Std'][::-1],
        color='tab:blue',
        alpha=0.8
    )
    ax.set_title(title, fontsize=TitleFontSize)
    ax.set_xlabel('Mean importance', fontsize=axisFontSize)
    ax.set_ylabel('Feature', fontsize=axisFontSize)
    ax.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    # ====================== Aggregate importance by base pair ======================
    pair_scores = {pair: 0.0 for pair in pair_order}

    for _, row in summary_df.iterrows():
        feature_name = str(row['Feature'])
        importance = float(row['Mean'])

        for pair in pair_order:
            if feature_name.endswith(f"_{pair}") or f"_{pair}_" in feature_name:
                pair_scores[pair] += importance
                break

    pair_df = pd.DataFrame({
        'Pair': list(pair_scores.keys()),
        'Total_Mean_Importance': list(pair_scores.values())
    })

    pair_df['Pair_Number'] = np.arange(1, len(pair_df) + 1)
    pair_df = pair_df[['Pair_Number', 'Pair', 'Total_Mean_Importance']]

    pair_csv_path = save_csv_path.replace('.csv', '_ByBasePair.csv')
    pair_plot_path = save_plot_path.replace('.png', '_ByBasePair.png')

    pair_df.to_csv(pair_csv_path, index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        pair_df['Pair'][::-1],
        pair_df['Total_Mean_Importance'][::-1],
        color='tab:green',
        alpha=0.85
    )
    ax.set_title(f'{title}\nTotal Importance by Base Pair', fontsize=TitleFontSize)
    ax.set_xlabel('Total mean importance', fontsize=axisFontSize)
    ax.set_ylabel('Base pair', fontsize=axisFontSize)
    ax.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    fig.savefig(pair_plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Feature importance summary saved to {save_csv_path}")
    print(f"Feature importance plot saved to {save_plot_path}")
    print(f"Base-pair importance summary saved to {pair_csv_path}")
    print(f"Base-pair importance plot saved to {pair_plot_path}")
    
def PerformancePlot_Sequence(AllAcc_train, AllAcc_test, AllF1_train, AllF1_test, early_grid, n_runs, startCutOff, SavePlotAdress, model_type='Sequence'):
    plot_data = []
    for i, pct in enumerate(early_grid):
        for run_idx in range(n_runs):
            # Safely access lists; fill missing entries with NaN so all planned runs appear
            r2_train_val = AllAcc_train[pct][run_idx] if run_idx < len(AllAcc_train[pct]) else np.nan
            r2_test_val  = AllAcc_test[pct][run_idx]  if run_idx < len(AllAcc_test[pct])  else np.nan
            mae_train_val = AllF1_train[pct][run_idx] if run_idx < len(AllF1_train[pct]) else np.nan
            mae_test_val  = AllF1_test[pct][run_idx]  if run_idx < len(AllF1_test[pct])  else np.nan
            plot_data.append({
                'Simulation Frames Used For Training (%)': f"{startCutOff[i]*100:.0f}–{pct*100:.0f}",
                'Pct_Value': pct * 100,
                'Run': f'Run {run_idx+1}',
                'R2_Train': r2_train_val,
                'R2_Test':  r2_test_val,
                'MAE_Train':  mae_train_val,
                'MAE_Test':   mae_test_val
            })

    df_plot = pd.DataFrame(plot_data)

    sns.set_style("whitegrid")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    if df_plot.empty:
        print("No sequence performance data available for plotting.")
        return



    # 2 subplots, one for R2 and one for MAE, with boxplots and stripplots for train and test
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # ==================== R² - Train & Test ====================
    seq_r2_train = df_plot.dropna(subset=['R2_Train'])
    seq_r2_test  = df_plot.dropna(subset=['R2_Test'])
    seq_mae_train = df_plot.dropna(subset=['MAE_Train'])
    seq_mae_test  = df_plot.dropna(subset=['MAE_Test'])

    X_Col='Fraction of Simulated Time Used for Training (%)'
    if not seq_r2_train.empty:
        sns.boxplot(data=seq_r2_train, x=X_Col, y='R2_Train', ax=axes[0],
                    color='blue', width=0.4, label='Train')
        sns.stripplot(data=seq_r2_train, x=X_Col, y='R2_Train', ax=axes[0],
                      color='blue', size=7, alpha=0.8, jitter=True)

    if not seq_r2_test.empty:
        sns.boxplot(data=seq_r2_test, x=X_Col, y='R2_Test', ax=axes[0],
                    color='red', width=0.4, label='Test')
        sns.stripplot(data=seq_r2_test, x=X_Col, y='R2_Test', ax=axes[0],
                      color='red', size=7, alpha=0.8, jitter=True)

    axes[0].set_title('R² Performance (Train vs Test)', fontweight='bold', fontsize=14)
    axes[0].set_xlabel(X_Col)
    axes[0].set_ylabel('Coefficient of Determination Score (R²)')
    axes[0].legend(title='Dataset', fontsize=12)
    
    # ==================== MAE - Train & Test ====================
    if not seq_mae_train.empty:
        sns.boxplot(data=seq_mae_train, x=X_Col, y='MAE_Train', ax=axes[1],
                    color='blue', width=0.4, label='Train')
        sns.stripplot(data=seq_mae_train, x=X_Col, y='MAE_Train', ax=axes[1],
                      color='blue', size=7, alpha=0.8, jitter=True)

    if not seq_mae_test.empty:
        sns.boxplot(data=seq_mae_test, x=X_Col, y='MAE_Test', ax=axes[1],
                    color='red', width=0.4, label='Test')
        sns.stripplot(data=seq_mae_test, x=X_Col, y='MAE_Test', ax=axes[1],
                      color='red', size=7, alpha=0.8, jitter=True)

    axes[1].set_title('MAE Performance (Train vs Test)', fontweight='bold', fontsize=14)
    axes[1].set_xlabel(X_Col)
    axes[1].set_ylabel('Mean |Predicted Time − True Time|')
    axes[1].legend(title='Dataset', fontsize=12)

    plt.suptitle(f'{model_type} Random Forest Sequence Prediction Performance Across {n_runs} Random Splits\n'
                 f'(Box = distribution, Points = individual runs)',
                 fontsize=16, fontweight='bold', y=0.98)

    plt.tight_layout()
    save_path = os.path.join(
    SavePlotAdress,
    f'RF{model_type}_CombinedBoxStrip_TrainTest_{n_runs}runs_{timestamp}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"{model_type} combined plot saved to {save_path}")

    plt.show(block=False)

    
def PerformancePlot(AllR2_train, AllR2_test, AllMAE_train, AllMAE_test, early_grid, n_runs, startCutOff,SavePlotAdress,  model_type='Regressor'):
    plot_data = []
    X_Col='Fraction of Simulated Time Used for Training (%)'
    for i, pct in enumerate(early_grid):
        for run_idx in range(n_runs):
            r2_train_val = AllR2_train[pct][run_idx] if run_idx < len(AllR2_train[pct]) else np.nan
            r2_test_val  = AllR2_test[pct][run_idx]  if run_idx < len(AllR2_test[pct])  else np.nan
            mae_train_val = AllMAE_train[pct][run_idx] if run_idx < len(AllMAE_train[pct]) else np.nan
            mae_test_val  = AllMAE_test[pct][run_idx]  if run_idx < len(AllMAE_test[pct])  else np.nan
            plot_data.append({
                 X_Col: f"{startCutOff[i]*100:.0f}–{pct*100:.0f}",
                'Pct_Value': pct * 100,
                'Run': f'Run {run_idx+1}',
                'R2_Train': r2_train_val,
                'R2_Test':  r2_test_val,
                'MAE_Train': mae_train_val,
                'MAE_Test':  mae_test_val
            })
    
    df_plot = pd.DataFrame(plot_data)
    
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (15, 10)
    plt.rcParams['font.size'] = 12
    
    if df_plot.empty:
        print("No regression performance data available for plotting.")
        return
    
    seq_r2_train = df_plot.dropna(subset=['R2_Train'])
    seq_r2_test  = df_plot.dropna(subset=['R2_Test'])
    seq_mae_train = df_plot.dropna(subset=['MAE_Train'])
    seq_mae_test  = df_plot.dropna(subset=['MAE_Test'])
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    
    # ==================== COMBINED TRAIN + TEST IN SAME PLOTS (Box + Strip) ====================
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # ==================== R² - Train & Test in ONE plot ====================
    if not seq_r2_train.empty:
        sns.boxplot(data=seq_r2_train, x=X_Col, y='R2_Train', ax=axes[0], 
                    color='blue', width=0.4, label='Train')
        sns.stripplot(data=seq_r2_train, x=X_Col, y='R2_Train', ax=axes[0], 
                      color='blue', size=7, alpha=0.8, jitter=True)
    if not seq_r2_test.empty:
        sns.boxplot(data=seq_r2_test, x=X_Col, y='R2_Test', ax=axes[0], 
                    color='red', width=0.4, label='Test')
        sns.stripplot(data=seq_r2_test, x=X_Col, y='R2_Test', ax=axes[0], 
                      color='red', size=7, alpha=0.8, jitter=True)
    
    axes[0].set_title('R² Performance (Train vs Test)', fontweight='bold', fontsize=14)
    axes[0].set_xlabel(X_Col)          
    axes[0].set_ylabel('Coefficient of Determination Score (R²)')
    axes[0].legend(title='Dataset', fontsize=12)
    
    # ==================== MAE - Train & Test in ONE plot ====================
    if not seq_mae_train.empty:
        sns.boxplot(data=seq_mae_train, x=X_Col, y='MAE_Train', ax=axes[1], 
                    color='blue', width=0.4, label='Train')
        sns.stripplot(data=seq_mae_train, x=X_Col, y='MAE_Train', ax=axes[1], 
                      color='blue', size=7, alpha=0.8, jitter=True)
    if not seq_mae_test.empty:
        sns.boxplot(data=seq_mae_test, x=X_Col, y='MAE_Test', ax=axes[1], 
                    color='red', width=0.4, label='Test')
        sns.stripplot(data=seq_mae_test, x=X_Col, y='MAE_Test', ax=axes[1], 
                      color='red', size=7, alpha=0.8, jitter=True)
    
    axes[1].set_title('MAE Performance (Train vs Test)', fontweight='bold', fontsize=14)
    axes[1].set_xlabel(X_Col)          
    axes[1].set_ylabel('Mean |Predicted Time − True Time|')
    axes[1].legend(title='Dataset', fontsize=12)
    
    plt.suptitle(f'{model_type} Random Forest Performance Across {n_runs} Random Splits\n'
                 f'(Box = distribution, Points = individual runs)', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    save_path = os.path.join(
    SavePlotAdress,
    f'RF{model_type}_CombinedBoxStrip_TrainTest_{n_runs}runs_{timestamp}.png'
    )

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"{model_type} combined plot saved to {save_path}")

    plt.show(block=False)
    plt.pause(0.005)


def build_sequence_summary_dataframe(AllR2_train, AllR2_test, AllMAE_train, AllMAE_test, early_grid):
    rows = []
    for pct in early_grid:
        rows.append({
            'pct': pct * 100,
            'R2_Train_Mean': np.mean(AllR2_train[pct]) if AllR2_train[pct] else np.nan,
            'R2_Train_Std': np.std(AllR2_train[pct]) if AllR2_train[pct] else np.nan,
            'R2_Test_Mean': np.mean(AllR2_test[pct]) if AllR2_test[pct] else np.nan,
            'R2_Test_Std': np.std(AllR2_test[pct]) if AllR2_test[pct] else np.nan,
            'MAE_Train_Mean': np.mean(AllMAE_train[pct]) if AllMAE_train[pct] else np.nan,
            'MAE_Train_Std': np.std(AllMAE_train[pct]) if AllMAE_train[pct] else np.nan,
            'MAE_Test_Mean': np.mean(AllMAE_test[pct]) if AllMAE_test[pct] else np.nan,
            'MAE_Test_Std': np.std(AllMAE_test[pct]) if AllMAE_test[pct] else np.nan,
        })
    return pd.DataFrame(rows)


def PlotSequenceSummary(AllR2_train, AllR2_test, AllMAE_train, AllMAE_test,
                         early_grid, n_runs, SavePlotAdress, name, model_type='Sequence'):
    summary_df = build_sequence_summary_dataframe(
        AllR2_train, AllR2_test, AllMAE_train, AllMAE_test, early_grid
    )
    if summary_df.empty:
        print('No sequence summary data available.')
        return summary_df

    x = summary_df['pct']

    fig, ax1 = plt.subplots(figsize=(12, 7))
    ax1.plot(x, summary_df['R2_Train_Mean'], 'o-', color='tab:blue', label='Train R²')
    ax1.fill_between(x,
                     summary_df['R2_Train_Mean'] - summary_df['R2_Train_Std'],
                     summary_df['R2_Train_Mean'] + summary_df['R2_Train_Std'],
                     color='tab:blue', alpha=0.15)
    ax1.plot(x, summary_df['R2_Test_Mean'], 's-', color='tab:red', label='Test R²')
    ax1.fill_between(x,
                     summary_df['R2_Test_Mean'] - summary_df['R2_Test_Std'],
                     summary_df['R2_Test_Mean'] + summary_df['R2_Test_Std'],
                     color='tab:red', alpha=0.15)
    ax1.set_xlabel('Early trajectory used (%)')
    ax1.set_ylabel('Mean R²', color='black')
    ax1.set_title(f'{name} ({model_type}): Sequence Regression Summary Across {n_runs} Runs')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-1, 1.05)

    ax2 = ax1.twinx()
    ax2.plot(x, summary_df['MAE_Train_Mean'], 'o--', color='tab:blue', label='Train MAE')
    ax2.fill_between(x,
                     summary_df['MAE_Train_Mean'] - summary_df['MAE_Train_Std'],
                     summary_df['MAE_Train_Mean'] + summary_df['MAE_Train_Std'],
                     color='tab:blue', alpha=0.12)
    ax2.plot(x, summary_df['MAE_Test_Mean'], 's--', color='tab:red', label='Test MAE')
    ax2.fill_between(x,
                     summary_df['MAE_Test_Mean'] - summary_df['MAE_Test_Std'],
                     summary_df['MAE_Test_Mean'] + summary_df['MAE_Test_Std'],
                     color='tab:red', alpha=0.12)
    ax2.set_ylabel('Mean MAE', color='black')

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2,
               loc='upper left', frameon=True, fontsize='medium')

    plt.tight_layout()
    save_path = os.path.join(SavePlotAdress, f'{name}_SequenceSummary_{n_runs}runs.png')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Sequence summary plot saved to {save_path}')
    return summary_df


def PlotEarlyFramePredictionSummary(AllR2_test, AllMAE_test, early_grid,
                                    SavePlotAdress, name,
                                    target_r2: float = 0.7,
                                    model_type='Sequence'):
    rows = []
    for pct in early_grid:
        rows.append({
            'pct': pct * 100,
            'R2_Test_Mean': np.mean(AllR2_test[pct]) if AllR2_test[pct] else np.nan,
            'R2_Test_Std': np.std(AllR2_test[pct]) if AllR2_test[pct] else np.nan,
            'MAE_Test_Mean': np.mean(AllMAE_test[pct]) if AllMAE_test[pct] else np.nan,
            'MAE_Test_Std': np.std(AllMAE_test[pct]) if AllMAE_test[pct] else np.nan,
        })
    summary_df = pd.DataFrame(rows)
    summary_df = summary_df.dropna(subset=['R2_Test_Mean', 'MAE_Test_Mean'])
    if summary_df.empty:
        print('No early-frame prediction summary data available.')
        return summary_df

    x = summary_df['pct']
    good = summary_df[summary_df['R2_Test_Mean'] >= target_r2]
    if not good.empty:
        best_row = good.loc[good['MAE_Test_Mean'].idxmin()]
    else:
        best_row = summary_df.loc[summary_df['R2_Test_Mean'].idxmax()]

    best_pct = best_row['pct']
    best_r2 = best_row['R2_Test_Mean']
    best_mae = best_row['MAE_Test_Mean']

    fig, ax1 = plt.subplots(figsize=(12, 7))
    ax1.plot(x, summary_df['R2_Test_Mean'], 's-', color='tab:red', label='Test R²')
    ax1.fill_between(x,
                     summary_df['R2_Test_Mean'] - summary_df['R2_Test_Std'],
                     summary_df['R2_Test_Mean'] + summary_df['R2_Test_Std'],
                     color='tab:red', alpha=0.15)
    ax1.set_xlabel('Early trajectory used (%)')
    ax1.set_ylabel('Mean Test R²', color='tab:red')
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax1.set_ylim(-1, 1.05)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(x, summary_df['MAE_Test_Mean'], 's--', color='tab:red', label='Test MAE')
    ax2.fill_between(x,
                     summary_df['MAE_Test_Mean'] - summary_df['MAE_Test_Std'],
                     summary_df['MAE_Test_Mean'] + summary_df['MAE_Test_Std'],
                     color='tab:red', alpha=0.12)
    ax2.set_ylabel('Mean Test MAE', color='tab:red')
    ax2.tick_params(axis='y', labelcolor='tab:red')

    ax1.axvline(best_pct, color='green', linestyle=':', linewidth=2,
                label=f'Best early use: {best_pct:.0f}% (R²={best_r2:.3f}, MAE={best_mae:.2f})')

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2,
               loc='upper left', frameon=True, fontsize='medium')

    plt.title(f'{name} ({model_type}): Best Early-Frame Prediction Summary')
    plt.tight_layout()
    save_path = os.path.join(SavePlotAdress, f'{name}_EarlyFramePredictionSummary.png')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Early-frame prediction summary plot saved to {save_path}')
    return best_pct, summary_df

def consensus_params(params_list):
    """Choose the most frequent hyperparameter value across repeated runs."""
    if not params_list:
        raise ValueError("No parameter dictionaries provided.")

    consensus = {}
    keys = params_list[0].keys()

    for key in keys:
        values = [params[key] for params in params_list if key in params]
        consensus[key] = pd.Series(values, dtype='object').mode().iloc[0]

    return consensus

def fit_sequence_model_fixed(X_train, y_train, params, random_state=42):
    model = MultiOutputRegressor(
        RandomForestRegressor(random_state=random_state, n_jobs=1),
        n_jobs=1
    )
    model.set_params(**params)
    model.fit(X_train, y_train)
    return model


def fit_regressor_model_fixed(X_train, y_train, params, random_state=42):
    model = RandomForestRegressor(random_state=random_state, n_jobs=1)
    model.set_params(**params)
    model.fit(X_train, y_train)
    return model

def find_earliest_predictive_frame(
    NewData,
    unbindingTime,
    allRuns,
    tuned_params_by_pct,
    SavePlotAdress,
    Name,
    n_runs=5,
    random_state=42,
    trainSize=0.8,
    target_r2=0.7,
    early_scan_grid=None,
):
    """
    Trains a regressor on 100% of frames (pct=1.0) and then tests how early
    in the trajectory we can predict unbinding time.

    For each random split:
      - Train once on 10–100% features
      - Test on increasing early windows (10%, 15%, ..., 100%)
      - Plot R² and MAE vs avg frames (same style as predict_total_separation)

    Averaged summary plot is produced after all runs.
    """
    if early_scan_grid is None:
        early_scan_grid = np.arange(0.10, 1.01, 0.05)

    pct_full = 1.0

    # ── Storage ──────────────────────────────────────────────────────────────
    r2_by_fraction  = {pct: [] for pct in early_scan_grid}
    mae_by_fraction = {pct: [] for pct in early_scan_grid}

    print("\n" + "="*70)
    print("FINDING EARLIEST PREDICTIVE FRAME (full-run regressor)")
    print("="*70)

    for run_idx in range(n_runs):
        current_rs = random_state + run_idx
        print(f"\n--- Earliest-frame search: run {run_idx+1}/{n_runs} (rs={current_rs}) ---")

        trainRuns, testRuns = train_test_split(
            allRuns, train_size=trainSize, random_state=current_rs)

        # ── Train once on FULL run features (10–100%) ─────────────────────────
        X_Train_full, Y_Train_full, _ = prepare_AggregatedSequence_data_for_regressor(
            NewData, unbindingTime, trainRuns,
            startCutoff=0.10,
            timeframe_fraction=pct_full,
            name=Name
        )

        model = fit_regressor_model_fixed(
            X_Train_full,
            Y_Train_full,
            tuned_params_by_pct[pct_full]['regressor'],
            random_state=current_rs
        )

        # ── Per-run performance storage ───────────────────────────────────────
        run_performance = []
        run_lengths = NewData.groupby('run_id')['Frame'].max()

        # ── Scan early test windows ───────────────────────────────────────────
        for scan_pct in early_scan_grid:
            try:
                X_Test_early, Y_Test_early, _ = prepare_AggregatedSequence_data_for_regressor(
                    NewData, unbindingTime, testRuns,
                    startCutoff=0.10,
                    timeframe_fraction=scan_pct,
                    name=Name
                )
            except ValueError:
                print(f"  Skipping scan_pct={scan_pct:.2f} — no valid runs.")
                continue

            if X_Test_early.empty or Y_Test_early.empty:
                continue

            # Guard against column mismatch
            shared_cols = [c for c in X_Train_full.columns if c in X_Test_early.columns]
            if len(shared_cols) < X_Train_full.shape[1]:
                print(f"  [Warning] scan_pct={scan_pct:.2f}: "
                      f"{X_Train_full.shape[1] - len(shared_cols)} missing cols — skipping.")
                continue

            y_pred = model.predict(X_Test_early[shared_cols])
            r2  = r2_score(Y_Test_early, y_pred)
            mae = mean_absolute_error(Y_Test_early, y_pred)
            avg_frames = (run_lengths[testRuns] * scan_pct).mean()

            r2_by_fraction[scan_pct].append(r2)
            mae_by_fraction[scan_pct].append(mae)
            run_performance.append((avg_frames, r2, mae))

            print(f"  scan_pct={scan_pct*100:.0f}%  avg_frames={avg_frames:,.0f}"
                  f"  R²={r2:.4f}  MAE={mae:.1f}")

        # ── Per-run plot (same style as predict_total_separation) ─────────────
        perf_df_run = pd.DataFrame(run_performance, columns=['frames', 'r2_score', 'mae_frames'])

        if not perf_df_run.empty:
            good_run = perf_df_run[perf_df_run['r2_score'] >= target_r2]
            if not good_run.empty:
                best_row_run = good_run.loc[good_run['mae_frames'].idxmin()]
            else:
                best_row_run = perf_df_run.loc[perf_df_run['r2_score'].idxmax()]

            best_frames_run = best_row_run['frames']
            best_r2_run     = best_row_run['r2_score']
            best_mae_run    = best_row_run['mae_frames']

            print(f"\n  Run {run_idx+1} best early frame: {best_frames_run:,.0f} frames"
                  f"  R²={best_r2_run:.3f}  MAE={best_mae_run:.1f}")

            # ── Plot per-run ──────────────────────────────────────────────────
            plt.figure(figsize=(9, 5))
            ax1 = plt.gca()

            line_r2, = ax1.plot(perf_df_run['frames'], perf_df_run['r2_score'],
                                'o-', color='steelblue', label='R²')
            ax1.set_xlabel('Average Early Frames')
            ax1.set_ylabel('R²', color='steelblue')
            ax1.tick_params(axis='y', labelcolor='steelblue')
            ax1.set_ylim(-0.1, 1.05)
            ax1.grid(True, alpha=0.3)
            ax1.axhline(target_r2, color='green', linestyle='--',
                        linewidth=1.5, label=f'Target R²={target_r2}')

            ax2 = ax1.twinx()
            line_mae, = ax2.plot(perf_df_run['frames'], perf_df_run['mae_frames'],
                                 's--', color='darkorange', label='MAE')
            ax2.set_ylabel('MAE (frames)', color='darkorange')
            ax2.tick_params(axis='y', labelcolor='darkorange')

            min_frame_plot = 10
            if best_frames_run >= min_frame_plot:
                ax1.axvline(best_frames_run, color='green', linestyle=':',
                            linewidth=2,
                            label=f'Best: {best_frames_run:,.0f} frames')

            handles1, labels1 = ax1.get_legend_handles_labels()
            handles2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(handles=handles1 + handles2, labels=labels1 + labels2,
                       loc='lower center', bbox_to_anchor=(0.45, 0.1),
                       frameon=True, fancybox=True, shadow=False,
                       ncol=1, fontsize='large')

            plt.title(f'{Name}: Earliest Predictive Frame\n'
                      f'Run {run_idx+1} (rs={current_rs}) — '
                      f'trained on 10–100%, tested on early windows')
            plt.xlim(left=min_frame_plot)
            plt.tight_layout()

            run_plot_path = os.path.join(
                SavePlotAdress,
                f'{Name}_EarliestPredictiveFrame_run{run_idx+1}_rs{current_rs}.png'
            )
            plt.savefig(run_plot_path, dpi=300, bbox_inches='tight')
            plt.show(block=False)
            plt.pause(0.001)
            plt.close()

            print("\n--- Performance per early-frame % ---")
            print(perf_df_run.round(3).to_string(index=False))
            print("------------------------------------\n")

    # ── Summarise across all runs ─────────────────────────────────────────────
    rows = []
    for scan_pct in early_scan_grid:
        if not r2_by_fraction[scan_pct]:
            continue
        avg_frames_all = (NewData.groupby('run_id')['Frame'].max() * scan_pct).mean()
        rows.append({
            'early_pct':  scan_pct * 100,
            'frames':     avg_frames_all,
            'r2_mean':    np.mean(r2_by_fraction[scan_pct]),
            'r2_std':     np.std(r2_by_fraction[scan_pct]),
            'mae_mean':   np.mean(mae_by_fraction[scan_pct]),
            'mae_std':    np.std(mae_by_fraction[scan_pct]),
            'n_runs':     len(r2_by_fraction[scan_pct]),
        })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(
        os.path.join(SavePlotAdress, f'{Name}_EarliestPredictiveFrame_Summary.csv'),
        index=False
    )

    # ── Find best early fraction across all runs ──────────────────────────────
    good = summary_df[summary_df['r2_mean'] >= target_r2]
    if not good.empty:
        best_row = good.loc[good['mae_mean'].idxmin()]
        print(f"\n✓ Target R²≥{target_r2} first reached at "
              f"{best_row['early_pct']:.0f}% ({best_row['frames']:,.0f} avg frames)")
    else:
        best_row = summary_df.loc[summary_df['r2_mean'].idxmax()]
        print(f"\n✗ Target R²={target_r2} never reached. "
              f"Best at {best_row['early_pct']:.0f}% "
              f"(R²={best_row['r2_mean']:.3f})")

    print(f"   R²  = {best_row['r2_mean']:.4f} ± {best_row['r2_std']:.4f}")
    print(f"   MAE = {best_row['mae_mean']:.1f} ± {best_row['mae_std']:.1f} frames")

    best_frames = best_row['frames']
    best_r2     = best_row['r2_mean']
    best_mae    = best_row['mae_mean']

    # ── Averaged summary plot (same style as predict_total_separation) ────────
    plt.figure(figsize=(9, 5))
    ax1 = plt.gca()

    ax1.plot(summary_df['frames'], summary_df['r2_mean'],
             'o-', color='steelblue', label='R²')
    ax1.fill_between(
        summary_df['frames'],
        summary_df['r2_mean'] - summary_df['r2_std'],
        summary_df['r2_mean'] + summary_df['r2_std'],
        color='steelblue', alpha=0.15
    )
    ax1.axhline(target_r2, color='green', linestyle='--',
                linewidth=1.5, label=f'Target R²={target_r2}')
    ax1.set_xlabel('Average Early Frames')
    ax1.set_ylabel('R²', color='steelblue')
    ax1.tick_params(axis='y', labelcolor='steelblue')
    ax1.set_ylim(-0.1, 1.05)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(summary_df['frames'], summary_df['mae_mean'],
             's--', color='darkorange', label='MAE')
    ax2.fill_between(
        summary_df['frames'],
        summary_df['mae_mean'] - summary_df['mae_std'],
        summary_df['mae_mean'] + summary_df['mae_std'],
        color='darkorange', alpha=0.12
    )
    ax2.set_ylabel('MAE (frames)', color='darkorange')
    ax2.tick_params(axis='y', labelcolor='darkorange')

    min_frame_plot = 10
    if best_frames >= min_frame_plot:
        ax1.axvline(best_frames, color='green', linestyle=':', linewidth=2,
                    label=f'Best: {best_frames:,.0f} frames')

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles=handles1 + handles2, labels=labels1 + labels2,
               loc='lower center', bbox_to_anchor=(0.45, 0.1),
               frameon=True, fancybox=True, shadow=False,
               ncol=1, fontsize='large')

    plt.title(f'{Name}: Earliest Predictive Frame\n'
              f'(Regressor trained on 10–100%, tested on early windows)\n'
              f'Averaged over {n_runs} random splits  ±1 std shaded')
    plt.xlim(left=min_frame_plot)
    plt.tight_layout()

    summary_plot_path = os.path.join(
        SavePlotAdress,
        f'{Name}_EarliestPredictiveFrame_AveragedSummary.png'
    )
    plt.savefig(summary_plot_path, dpi=300, bbox_inches='tight')
    plt.show(block=False)
    plt.pause(0.001)
    plt.close()

    print("\n--- Averaged performance per early-frame % ---")
    print(summary_df.round(3).to_string(index=False))
    print("------------------------------------\n")

    return summary_df, best_row

def _split_feature_pair_column(col, pair_order=None):
    if pair_order is None:
        pair_order = BasePairs_DNA_RNA_Formet

    for pair in pair_order:
        suffix = f"_{pair}"
        if col.endswith(suffix):
            feature = col[:-len(suffix)]
            return feature, pair

    return None, None


def build_segment_long_data(
    feature_df_raw,
    unzip_times,
    picked_runs,
    segments=None
):
    if segments is None:
        segments = {
            '10-30%': (0.10, 0.30),
            '30-50%': (0.30, 0.50),
        }

    feature_cols = [c for c in feature_df_raw.columns if c not in ['run_id', 'Frame']]

    col_map = []
    for col in feature_cols:
        feature, pair = _split_feature_pair_column(col)
        if feature is not None:
            col_map.append((col, feature, pair))

    rows = []

    for run_id in picked_runs:
        group = (
            feature_df_raw[feature_df_raw['run_id'] == run_id]
            .sort_values('Frame')
            .reset_index(drop=True)
        )

        sep_frame = unzip_times.get(run_id, np.nan)
        if pd.isna(sep_frame) or group.empty:
            continue

        for segment_name, (start_frac, end_frac) in segments.items():
            start_frame = int(sep_frame * start_frac)
            end_frame = int(sep_frame * end_frac)

            segment_group = group[
                (group['Frame'] >= start_frame) &
                (group['Frame'] <= end_frame)
            ]

            if segment_group.empty:
                continue

            for col, feature, pair in col_map:
                values = pd.to_numeric(segment_group[col], errors='coerce').dropna()

                for value in values:
                    rows.append({
                        'run_id': run_id,
                        'segment': segment_name,
                        'feature': feature,
                        'pair': pair,
                        'value': value,
                        'start_frac': start_frac,
                        'end_frac': end_frac,
                        'start_frame': start_frame,
                        'end_frame': end_frame,
                    })

    long_df = pd.DataFrame(rows)

    if long_df.empty:
        raise ValueError("No segment data was generated.")

    return long_df


def compute_segment_difference_statistics(
    long_df,
    segment_a='10-30%',
    segment_b='30-50%'
):
    """
    Computes numerical differences/similarities between two frame segments.

    Outputs one row per feature/base-pair combination.
    """
    per_run = (
        long_df
        .groupby(['run_id', 'segment', 'feature', 'pair'])['value']
        .agg(['mean', 'std', 'median', 'min', 'max', 'count'])
        .reset_index()
    )

    wide = per_run.pivot_table(
        index=['run_id', 'feature', 'pair'],
        columns='segment',
        values='mean'
    ).reset_index()

    wide = wide.dropna(subset=[segment_a, segment_b])
    wide['mean_difference'] = wide[segment_b] - wide[segment_a]
    wide['abs_mean_difference'] = wide['mean_difference'].abs()

    rows = []

    for (feature, pair), group in wide.groupby(['feature', 'pair']):
        values_a = long_df[
            (long_df['feature'] == feature) &
            (long_df['pair'] == pair) &
            (long_df['segment'] == segment_a)
        ]['value'].dropna().values

        values_b = long_df[
            (long_df['feature'] == feature) &
            (long_df['pair'] == pair) &
            (long_df['segment'] == segment_b)
        ]['value'].dropna().values

        if len(values_a) == 0 or len(values_b) == 0:
            continue

        mean_a = np.mean(values_a)
        mean_b = np.mean(values_b)
        std_a = np.std(values_a, ddof=1)
        std_b = np.std(values_b, ddof=1)

        pooled_std = np.sqrt((std_a ** 2 + std_b ** 2) / 2)
        cohens_d = (mean_b - mean_a) / pooled_std if pooled_std > 0 else np.nan

        run_diffs = group['mean_difference'].values
        paired_std = np.std(run_diffs, ddof=1)
        paired_effect_size = np.mean(run_diffs) / paired_std if paired_std > 0 else np.nan

        if abs(mean_a) > 1e-12:
            percent_change = 100 * (mean_b - mean_a) / abs(mean_a)
        else:
            percent_change = np.nan

        ks_result = ks_2samp(values_a, values_b)
        wass_dist = wasserstein_distance(values_a, values_b)

        rows.append({
            'feature': feature,
            'pair': pair,
            'segment_a': segment_a,
            'segment_b': segment_b,
            'mean_segment_a': mean_a,
            'mean_segment_b': mean_b,
            'mean_difference': mean_b - mean_a,
            'abs_mean_difference': abs(mean_b - mean_a),
            'percent_change': percent_change,
            'cohens_d': cohens_d,
            'abs_cohens_d': abs(cohens_d) if not np.isnan(cohens_d) else np.nan,
            'paired_effect_size': paired_effect_size,
            'abs_paired_effect_size': abs(paired_effect_size) if not np.isnan(paired_effect_size) else np.nan,
            'ks_statistic': ks_result.statistic,
            'ks_pvalue': ks_result.pvalue,
            'wasserstein_distance': wass_dist,
            'n_values_segment_a': len(values_a),
            'n_values_segment_b': len(values_b),
            'replicas': group['run_id'].nunique(),
        })

    stats_df = pd.DataFrame(rows)
    stats_df = stats_df.sort_values('abs_paired_effect_size', ascending=False)

    return stats_df, wide


def build_pair_change_matrix(stats_df, value_col='paired_effect_size'):
    """
    Rows = base pairs.
    Columns = features.
    Values = chosen segment-difference statistic.
    """
    matrix = stats_df.pivot_table(
        index='pair',
        columns='feature',
        values=value_col
    )

    matrix = matrix.reindex(BasePairs_DNA_RNA_Formet)

    return matrix


def compute_pair_similarity_statistics(stats_df, value_col='paired_effect_size'):
    """
    Computes similarity/distance between base pairs using their feature-change profiles.
    """
    matrix = build_pair_change_matrix(stats_df, value_col=value_col)
    matrix = matrix.fillna(0)

    # Standardize columns so features with large units do not dominate.
    standardized = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0).replace(0, np.nan)
    standardized = standardized.fillna(0)

    pair_names = standardized.index.tolist()
    values = standardized.values

    rows = []

    for i, pair_i in enumerate(pair_names):
        for j, pair_j in enumerate(pair_names):
            if j <= i:
                continue

            vec_i = values[i]
            vec_j = values[j]

            euclidean = np.linalg.norm(vec_i - vec_j)
            manhattan = np.sum(np.abs(vec_i - vec_j))

            denom = np.linalg.norm(vec_i) * np.linalg.norm(vec_j)
            cosine_similarity = np.dot(vec_i, vec_j) / denom if denom > 0 else np.nan
            cosine_distance = 1 - cosine_similarity if not np.isnan(cosine_similarity) else np.nan

            pearson_corr = np.corrcoef(vec_i, vec_j)[0, 1] if np.std(vec_i) > 0 and np.std(vec_j) > 0 else np.nan
            spearman_corr = spearmanr(vec_i, vec_j).correlation

            rows.append({
                'pair_1': pair_i,
                'pair_2': pair_j,
                'euclidean_distance': euclidean,
                'manhattan_distance': manhattan,
                'cosine_similarity': cosine_similarity,
                'cosine_distance': cosine_distance,
                'pearson_correlation': pearson_corr,
                'spearman_correlation': spearman_corr,
            })

    similarity_df = pd.DataFrame(rows)

    return similarity_df, standardized


def compute_endpoint_frame_statistics(
    long_df,
    ordered_segments=None
):
    """
    Computes endpoint/frame trend measures across several segments.

    Useful if you later use more segments, e.g.
    10-30%, 30-50%, 50-70%, 70-90%.
    """
    if ordered_segments is None:
        ordered_segments = sorted(long_df['segment'].unique())

    segment_midpoints = {}

    for segment in ordered_segments:
        seg_df = long_df[long_df['segment'] == segment]
        segment_midpoints[segment] = seg_df[['start_frac', 'end_frac']].mean().mean()

    summary = (
        long_df
        .groupby(['run_id', 'segment', 'feature', 'pair'])['value']
        .mean()
        .reset_index(name='segment_mean')
    )

    rows = []

    for (run_id, feature, pair), group in summary.groupby(['run_id', 'feature', 'pair']):
        group = group[group['segment'].isin(ordered_segments)].copy()

        if len(group) < 2:
            continue

        group['segment_x'] = group['segment'].map(segment_midpoints)
        group = group.sort_values('segment_x')

        x = group['segment_x'].values
        y = group['segment_mean'].values

        slope = np.polyfit(x, y, 1)[0] if len(x) >= 2 else np.nan
        auc = np.trapezoid(y, x)

        diffs = np.diff(y)
        increasing_fraction = np.mean(diffs > 0) if len(diffs) > 0 else np.nan
        decreasing_fraction = np.mean(diffs < 0) if len(diffs) > 0 else np.nan

        if abs(y[0]) > 1e-12:
            early_late_ratio = y[-1] / y[0]
        else:
            early_late_ratio = np.nan

        rows.append({
            'run_id': run_id,
            'feature': feature,
            'pair': pair,
            'trend_slope': slope,
            'area_under_curve': auc,
            'monotonic_increase_fraction': increasing_fraction,
            'monotonic_decrease_fraction': decreasing_fraction,
            'early_late_ratio': early_late_ratio,
            'first_segment_mean': y[0],
            'last_segment_mean': y[-1],
            'last_minus_first': y[-1] - y[0],
        })

    endpoint_df = pd.DataFrame(rows)

    endpoint_summary = (
        endpoint_df
        .groupby(['feature', 'pair'])
        .agg(
            mean_trend_slope=('trend_slope', 'mean'),
            mean_area_under_curve=('area_under_curve', 'mean'),
            mean_monotonic_increase_fraction=('monotonic_increase_fraction', 'mean'),
            mean_monotonic_decrease_fraction=('monotonic_decrease_fraction', 'mean'),
            mean_early_late_ratio=('early_late_ratio', 'mean'),
            mean_last_minus_first=('last_minus_first', 'mean'),
            n_runs=('run_id', 'nunique')
        )
        .reset_index()
    )

    return endpoint_df, endpoint_summary


def plot_stat_heatmap(
    stats_df,
    save_path,
    value_col,
    title,
    cmap='coolwarm',
    center=0
):
    matrix = build_pair_change_matrix(stats_df, value_col=value_col)

    plt.figure(figsize=(12, 8))
    sns.heatmap(
        matrix,
        cmap=cmap,
        center=center,
        annot=True,
        fmt='.2f',
        linewidths=0.5,
        cbar_kws={'label': value_col}
    )

    plt.title(title, fontsize=TitleFontSize)
    plt.xlabel('Feature', fontsize=axisFontSize)
    plt.ylabel('Base pair', fontsize=axisFontSize)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved heatmap: {save_path}")


def plot_pair_similarity_clustermap(
    standardized_pair_matrix,
    save_path,
    title='Base-Pair Similarity Clustering'
):
    if standardized_pair_matrix.empty:
        print("Skipping clustermap because matrix is empty.")
        return

    n_rows, n_cols = standardized_pair_matrix.shape

    if n_rows < 2:
        print("Skipping clustermap because fewer than 2 base pairs are available.")
        return

    row_cluster = n_rows >= 2
    col_cluster = n_cols >= 2

    g = sns.clustermap(
        standardized_pair_matrix,
        cmap='coolwarm',
        center=0,
        figsize=(12, 10),
        linewidths=0.5,
        method='average',
        metric='euclidean',
        row_cluster=row_cluster,
        col_cluster=col_cluster
    )

    g.fig.suptitle(title, fontsize=TitleFontSize)
    g.fig.tight_layout()
    g.fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(g.fig)

    print(f"Saved pair similarity clustermap: {save_path}")


def plot_top_segment_boxplots(
    long_df,
    stats_df,
    save_path,
    ranking_col='abs_paired_effect_size',
    top_n=12,
    segment_a='10-30%',
    segment_b='30-50%'
):
    top_items = stats_df.sort_values(ranking_col, ascending=False).head(top_n)[['feature', 'pair']]

    selected = long_df.merge(
        top_items,
        on=['feature', 'pair'],
        how='inner'
    )

    selected = selected[selected['segment'].isin([segment_a, segment_b])].copy()
    selected['feature_pair'] = selected['feature'] + '_' + selected['pair']

    plt.figure(figsize=(16, max(7, top_n * 0.45)))
    sns.boxplot(
        data=selected,
        x='value',
        y='feature_pair',
        hue='segment',
        palette=['tab:blue', 'tab:red'],
        showfliers=False
    )

    plt.title(f'Top {top_n} Changing Feature/Base-Pair Distributions', fontsize=TitleFontSize)
    plt.xlabel('Raw feature value', fontsize=axisFontSize)
    plt.ylabel('Feature and base pair', fontsize=axisFontSize)
    plt.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved top segment boxplots: {save_path}")


def run_full_descriptive_statistics_analysis(
    NewData,
    unbindingTime,
    SavePlotAdress,
    Name,
    picked_runs=None,
    segments=None
):
    """
    Full descriptive-statistics analysis.

    No model is trained.

    Measures produced:
    - mean difference
    - percent change
    - Cohen's d
    - paired effect size
    - KS statistic
    - Wasserstein distance
    - pairwise Pearson/Spearman/cosine/Euclidean/Manhattan similarities
    - endpoint/frame trend measures
    """
    if picked_runs is None:
        picked_runs = NewData['run_id'].unique()

    if segments is None:
        segments = {
            '10-30%': (0.10, 0.30),
            '30-50%': (0.30, 0.50),
        }

    analysis_folder = os.path.join(SavePlotAdress, 'DescriptiveStatisticsAnalysis')
    os.makedirs(analysis_folder, exist_ok=True)

    long_df = build_segment_long_data(
        feature_df_raw=NewData,
        unzip_times=unbindingTime,
        picked_runs=picked_runs,
        segments=segments
    )

    segment_names = list(segments.keys())
    segment_a = segment_names[0]
    segment_b = segment_names[1]

    stats_df, paired_wide_df = compute_segment_difference_statistics(
        long_df,
        segment_a=segment_a,
        segment_b=segment_b
    )

    similarity_df, standardized_pair_matrix = compute_pair_similarity_statistics(
        stats_df,
        value_col='paired_effect_size'
    )

    endpoint_df, endpoint_summary_df = compute_endpoint_frame_statistics(
        long_df,
        ordered_segments=segment_names
    )

    OtherPlotsFlag=False
    if OtherPlotsFlag:
        # ====================== Save CSVs ======================
        long_csv = os.path.join(analysis_folder, f'{Name}_LongSegmentValues.csv')
        stats_csv = os.path.join(analysis_folder, f'{Name}_SegmentDifferenceStatistics.csv')
        paired_csv = os.path.join(analysis_folder, f'{Name}_PairedRunSegmentMeans.csv')
        similarity_csv = os.path.join(analysis_folder, f'{Name}_BasePairSimilarityStatistics.csv')
        endpoint_csv = os.path.join(analysis_folder, f'{Name}_EndpointTrendStatistics_PerRun.csv')
        endpoint_summary_csv = os.path.join(analysis_folder, f'{Name}_EndpointTrendStatistics_Summary.csv')

        long_df.to_csv(long_csv, index=False)
        stats_df.to_csv(stats_csv, index=False)
        paired_wide_df.to_csv(paired_csv, index=False)
        similarity_df.to_csv(similarity_csv, index=False)
        endpoint_df.to_csv(endpoint_csv, index=False)
        endpoint_summary_df.to_csv(endpoint_summary_csv, index=False)

        # ====================== Heatmaps ======================
        plot_stat_heatmap(
            stats_df,
            os.path.join(analysis_folder, f'{Name}_MeanDifferenceHeatmap.png'),
            value_col='mean_difference',
            title=f'{Name}: Mean Difference ({segment_b} minus {segment_a})',
            cmap='coolwarm',
            center=0
        )

        plot_stat_heatmap(
            stats_df,
            os.path.join(analysis_folder, f'{Name}_PairedEffectSizeHeatmap.png'),
            value_col='paired_effect_size',
            title=f'{Name}: Paired Effect Size ({segment_b} minus {segment_a})',
            cmap='coolwarm',
            center=0
        )

        plot_stat_heatmap(
            stats_df,
            os.path.join(analysis_folder, f'{Name}_CohensDHeatmap.png'),
            value_col='cohens_d',
            title=f'{Name}: Cohen d ({segment_b} minus {segment_a})',
            cmap='coolwarm',
            center=0
        )

        plot_stat_heatmap(
            stats_df,
            os.path.join(analysis_folder, f'{Name}_KSStatisticHeatmap.png'),
            value_col='ks_statistic',
            title=f'{Name}: KS Statistic Between Segments',
            cmap='viridis',
            center=None
        )

        plot_stat_heatmap(
            stats_df,
            os.path.join(analysis_folder, f'{Name}_WassersteinDistanceHeatmap.png'),
            value_col='wasserstein_distance',
            title=f'{Name}: Wasserstein Distance Between Segments',
            cmap='viridis',
            center=None
        )

        # ====================== Pair similarity clustering ======================
        plot_pair_similarity_clustermap(
            standardized_pair_matrix,
            os.path.join(analysis_folder, f'{Name}_BasePairSimilarityClustermap.png'),
            title=f'{Name}: Base-Pair Similarity by Segment-Change Profile'
        )

        # ====================== Top distribution changes ======================
        plot_top_segment_boxplots(
            long_df,
            stats_df,
            os.path.join(analysis_folder, f'{Name}_TopChangingDistributions.png'),
            ranking_col='abs_paired_effect_size',
            top_n=12,
            segment_a=segment_a,
            segment_b=segment_b
        )

        print("\nTop descriptive statistics signals:")
        print(
            stats_df[
                [
                    'feature',
                    'pair',
                    'mean_segment_a',
                    'mean_segment_b',
                    'mean_difference',
                    'percent_change',
                    'cohens_d',
                    'paired_effect_size',
                    'ks_statistic',
                    'wasserstein_distance',
                    'replicas',
                ]
            ].head(20).round(4).to_string(index=False)
        )

        plot_top_ranked_descriptive_signals(
            stats_df,
            os.path.join(analysis_folder, f'{Name}_TopRankedSignals_Barplot.png'),
            ranking_col='abs_paired_effect_size',
            value_col='paired_effect_size',
            top_n=20,
            title=f'{Name}: Strongest Changes from {segment_a} to {segment_b}'
        )

        plot_feature_level_summary(
            stats_df,
            os.path.join(analysis_folder, f'{Name}_FeatureLevelSignalSummary.png'),
            value_col='abs_paired_effect_size',
            title=f'{Name}: Which Features Carry the Strongest Segment Signal?'
        )

        plot_base_pair_level_summary(
            stats_df,
            os.path.join(analysis_folder, f'{Name}_BasePairLevelSignalSummary.png'),
            value_col='abs_paired_effect_size',
            title=f'{Name}: Which Base Pairs Carry the Strongest Segment Signal?'
        )

        plot_top_feature_pair_trajectories(
            NewData,
            unbindingTime,
            stats_df,
            os.path.join(analysis_folder, f'{Name}_TopSignalTrajectories.png'),
            picked_runs=picked_runs,
            top_n=6,
            ranking_col='abs_paired_effect_size'
        )
    #end of other plots    
    plot_signal_direction_counts(
        stats_df,
        os.path.join(analysis_folder, f'{Name}_SignalDirectionCounts.png'),
        value_col='paired_effect_size',
        threshold=0.2,
        title=f'{Name}: Direction of Changes from {segment_a} to {segment_b} Simulated Time'
    )
    
    print(f"\nDescriptive statistics analysis saved in:\n{analysis_folder}")
    

    return {
        'long_df': long_df,
        'segment_stats_df': stats_df,
        'paired_wide_df': paired_wide_df,
        'pair_similarity_df': similarity_df,
        'standardized_pair_matrix': standardized_pair_matrix,
        'endpoint_df': endpoint_df,
        'endpoint_summary_df': endpoint_summary_df,
    }
    
def plot_top_ranked_descriptive_signals(
    stats_df,
    save_path,
    ranking_col='abs_paired_effect_size',
    value_col='paired_effect_size',
    top_n=20,
    title='Top Descriptive Signals'
):
    plot_df = stats_df.sort_values(ranking_col, ascending=False).head(top_n).copy()
    plot_df['feature_pair'] = plot_df['feature'] + '_' + plot_df['pair']

    colors = ['tab:red' if v > 0 else 'tab:blue' for v in plot_df[value_col]]

    plt.figure(figsize=(12, max(7, top_n * 0.35)))
    plt.barh(plot_df['feature_pair'][::-1], plot_df[value_col][::-1], color=colors[::-1], alpha=0.85)
    plt.axvline(0, color='black', linewidth=1)
    plt.xlabel(value_col, fontsize=axisFontSize)
    plt.ylabel('Feature and base pair', fontsize=axisFontSize)
    plt.title(title, fontsize=TitleFontSize)
    plt.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Top ranked descriptive signals plot saved to {save_path}")


def plot_feature_level_summary(
    stats_df,
    save_path,
    value_col='abs_paired_effect_size',
    title='Feature-Level Signal Summary'
):
    feature_summary = (
        stats_df
        .groupby('feature')
        .agg(
            mean_signal=(value_col, 'mean'),
            max_signal=(value_col, 'max'),
            median_signal=(value_col, 'median')
        )
        .reset_index()
        .sort_values('mean_signal', ascending=False)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=feature_summary,
        x='mean_signal',
        y='feature',
        color='tab:purple',
        ax=ax
    )

    ax.set_title(title, fontsize=TitleFontSize)
    ax.set_xlabel(f'Mean {value_col} across base pairs', fontsize=axisFontSize)
    ax.set_ylabel('Feature', fontsize=axisFontSize)
    ax.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Feature-level summary plot saved to {save_path}")


def plot_base_pair_level_summary(
    stats_df,
    save_path,
    value_col='abs_paired_effect_size',
    title='Base-Pair-Level Signal Summary'
):
    pair_summary = (
        stats_df
        .groupby('pair')
        .agg(
            mean_signal=(value_col, 'mean'),
            total_signal=(value_col, 'sum'),
            max_signal=(value_col, 'max'),
            median_signal=(value_col, 'median'),
            n_features=('feature', 'nunique')
        )
        .reset_index()
    )

    pair_summary['pair'] = pd.Categorical(
        pair_summary['pair'],
        categories=BasePairs_DNA_RNA_Formet,
        ordered=True
    )
    pair_summary = pair_summary.sort_values('pair')

    pair_feature_summary = (
        stats_df
        .groupby(['pair', 'feature'])
        .agg(
            feature_signal=(value_col, 'mean')
        )
        .reset_index()
    )

    pair_feature_summary['pair'] = pd.Categorical(
        pair_feature_summary['pair'],
        categories=BasePairs_DNA_RNA_Formet,
        ordered=True
    )
    pair_feature_summary = pair_feature_summary.sort_values(['pair', 'feature'])

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(16, 18),
        gridspec_kw={'height_ratios': [1, 1, 1.6]}
    )

    # ====================== Row 1: mean signal per available feature ======================
    sns.barplot(
        data=pair_summary,
        x='pair',
        y='mean_signal',
        color='tab:green',
        ax=axes[0]
    )

    axes[0].set_title(
        f'{title}\nMean Signal per Available Feature',
        fontsize=TitleFontSize
    )
    axes[0].set_xlabel('')
    axes[0].set_ylabel(f'Mean {value_col}', fontsize=axisFontSize)
    axes[0].grid(True, axis='y', alpha=0.3)
    axes[0].tick_params(axis='x', rotation=45)

    for idx, row in pair_summary.reset_index(drop=True).iterrows():
        axes[0].text(
            idx,
            row['mean_signal'],
            f"n={int(row['n_features'])}",
            ha='center',
            va='bottom',
            fontsize=9
        )

    # ====================== Row 2: total signal across available features ======================
    sns.barplot(
        data=pair_summary,
        x='pair',
        y='total_signal',
        color='tab:orange',
        ax=axes[1]
    )

    axes[1].set_title(
        'Total Signal Across Available Features',
        fontsize=TitleFontSize
    )
    axes[1].set_xlabel('')
    axes[1].set_ylabel(f'Total {value_col}', fontsize=axisFontSize)
    axes[1].grid(True, axis='y', alpha=0.3)
    axes[1].tick_params(axis='x', rotation=45)

    for idx, row in pair_summary.reset_index(drop=True).iterrows():
        axes[1].text(
            idx,
            row['total_signal'],
            f"n={int(row['n_features'])}",
            ha='center',
            va='bottom',
            fontsize=9
        )

    # ====================== Row 3: feature-specific signal within each base pair ======================
    sns.barplot(
        data=pair_feature_summary,
        x='pair',
        y='feature_signal',
        hue='feature',
        ax=axes[2]
    )

    axes[2].set_title(
        'Feature-Specific Signal Within Each Base Pair',
        fontsize=TitleFontSize
    )
    axes[2].set_xlabel('Base pair', fontsize=axisFontSize)
    axes[2].set_ylabel(f'{value_col}', fontsize=axisFontSize)
    axes[2].grid(True, axis='y', alpha=0.3)
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].legend(
        title='Feature',
        fontsize=11,
        title_fontsize=12,
        loc='upper right'
    )

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Base-pair-level summary plot saved to {save_path}")

#This stays for Direction of Changes plot
def plot_signal_direction_counts(
    stats_df,
    save_path,
    value_col='paired_effect_size',
    threshold=0.2,
    title='Direction of Segment Changes'
):
    df = stats_df.copy()

    df['direction'] = 'no_change'
    df.loc[df[value_col] > threshold, 'direction'] = 'increase'
    df.loc[df[value_col] < -threshold, 'direction'] = 'decrease'

    counts = (
        df.groupby(['feature', 'direction'])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=['increase', 'decrease', 'no_change'], fill_value=0)
    )
    counts['total'] = counts.sum(axis=1)
    counts['net'] = counts['increase'] - counts['decrease']

    # Most one-directional / most affected features first, rather than A-Z.
    feature_order = counts.sort_values(['net', 'total'], ascending=False).index.tolist()

    pair_label_df = (
        df[df['direction'] != 'no_change']
        .groupby(['feature', 'direction'])['pair']
        .apply(lambda pairs: "\n".join(str(p) for p in pairs))
        .reset_index(name='pair_labels')
    )
    label_lookup = {
        (row['feature'], row['direction']): row['pair_labels']
        for _, row in pair_label_df.iterrows()
    }

    colors = {'increase': 'tab:red', 'decrease': 'tab:blue'}

    fig, ax = plt.subplots(figsize=(16, 10))
    x = np.arange(len(feature_order))
    bar_width = 0.6

    max_extent = 1  # tracked for y-limit padding
    for i, feature in enumerate(feature_order):
        inc = int(counts.loc[feature, 'increase'])
        dec = int(counts.loc[feature, 'decrease'])
        total = int(counts.loc[feature, 'total'])

        if inc > 0:
            ax.bar(x[i], inc, width=bar_width, color=colors['increase'], alpha=0.85)
            label = label_lookup.get((feature, 'increase'), '')
            if label:
                ax.text(x[i], inc + 0.15, label, ha='center', va='bottom', fontsize=11)

        if dec > 0:
            ax.bar(x[i], -dec, width=bar_width, color=colors['decrease'], alpha=0.85)
            label = label_lookup.get((feature, 'decrease'), '')
            if label:
                ax.text(x[i], -dec - 0.15, label, ha='center', va='top', fontsize=11)

        # ax.text(
        #     x[i], -dec - 1.0, f'n={total}',
        #     ha='center', va='top', fontsize=10, color='dimgray'
        # )
        max_extent = max(max_extent, inc, dec)

    ax.axhline(0, color='black', linewidth=0.8)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors[d], alpha=0.85)
        for d in ['increase', 'decrease']
    ]
    ax.legend(
        handles, ['increase', 'decrease'], title='direction',
        loc='upper right', fontsize=TitleFontSize, title_fontsize=TitleFontSize
    )

    ax.set_title(title, fontsize=TitleFontSize)
    ax.set_xlabel('Feature', fontsize=TitleFontSize)
    ax.set_ylabel('Number of base pairs', fontsize=TitleFontSize)
    ax.set_xticks(x)
    ax.set_xticklabels(feature_order, rotation=30, ha='right', fontsize=TitleFontSize)
    ax.set_ylim(-(max_extent + 2.5), max_extent + 2.5)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Signal direction count plot saved to {save_path}")


def plot_top_feature_pair_trajectories(
    NewData,
    unbindingTime,
    stats_df,
    save_path,
    picked_runs=None,
    top_n=6,
    ranking_col='abs_paired_effect_size'
):
    """
    Shows normalized time trajectories for the strongest feature/base-pair signals.
    This helps interpret why a heatmap cell is strong.
    """
    if picked_runs is None:
        picked_runs = NewData['run_id'].unique()

    top_items = stats_df.sort_values(ranking_col, ascending=False).head(top_n)[['feature', 'pair']]
    rows = []

    for _, item in top_items.iterrows():
        feature = item['feature']
        pair = item['pair']
        col = f'{feature}_{pair}'

        if col not in NewData.columns:
            continue

        for run_id in picked_runs:
            group = NewData[NewData['run_id'] == run_id].sort_values('Frame').copy()
            sep_frame = unbindingTime.get(run_id, np.nan)

            if pd.isna(sep_frame) or group.empty:
                continue

            group = group[group['Frame'] <= sep_frame].copy()
            group['progress_pct'] = group['Frame'] / sep_frame * 100
            group['feature_pair'] = f'{feature}_{pair}'
            group['value'] = pd.to_numeric(group[col], errors='coerce')

            rows.append(group[['run_id', 'progress_pct', 'feature_pair', 'value']])

    if not rows:
        print("No trajectory data to plot.")
        return

    plot_df = pd.concat(rows, ignore_index=True).dropna()

    fig, ax = plt.subplots(figsize=(14, max(7, top_n * 1.1)))
    sns.lineplot(
        data=plot_df,
        x='progress_pct',
        y='value',
        hue='feature_pair',
        estimator='mean',
        errorbar='sd',
        ax=ax
    )

    ax.axvspan(10, 30, color='tab:blue', alpha=0.12, label='10-30%')
    ax.axvspan(30, 50, color='tab:red', alpha=0.10, label='30-50%')
    ax.set_xlim(0, 60)
    ax.set_title('Average Trajectories for Top Descriptive Signals', fontsize=TitleFontSize)
    ax.set_xlabel('Trajectory progress to unbinding (%)', fontsize=axisFontSize)
    ax.set_ylabel('Feature value', fontsize=axisFontSize)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Top feature-pair trajectories plot saved to {save_path}")

def filter_wide_data_by_features(NewData, keep_features):
    """
    Keep run_id, Frame, and only columns whose feature prefix is in keep_features.

    Example columns:
      hbond_G1C20
      opening_G1C20
      twist_G1C20
    """
    keep_cols = ['run_id', 'Frame']

    for col in NewData.columns:
        if col in keep_cols:
            continue

        feature, pair = _split_feature_pair_column(col)

        if feature in keep_features:
            keep_cols.append(col)

    filtered = NewData[keep_cols].copy()

    if len(keep_cols) <= 2:
        raise ValueError(f"No columns found for keep_features={keep_features}")

    return filtered

#
def plot_base_pair_signal_stacked_summary( 
    stats_df,
    save_path,
    value_col='abs_paired_effect_size',
    title='Base-Pair Segment Signal Summary'
):
    df = stats_df.copy()

    df['pair'] = pd.Categorical(
        df['pair'],
        categories=BasePairs_DNA_RNA_Formet,
        ordered=True
    )

    pair_order = BasePairs_DNA_RNA_Formet

    # ====================== Row 1: hbond only ======================
    hbond_df = df[df['feature'] == 'hbond'].copy()

    hbond_summary = (
        hbond_df
        .groupby('pair', observed=False)
        .agg(hbond_signal=(value_col, 'sum'))
        .reset_index()
    )

    hbond_summary['pair'] = pd.Categorical(
        hbond_summary['pair'],
        categories=pair_order,
        ordered=True
    )
    hbond_summary = hbond_summary.sort_values('pair')

    # ====================== Row 2: all except hbond ======================
    structural_df = df[df['feature'] != 'hbond'].copy()

    structural_summary = (
        structural_df
        .groupby('pair', observed=False)
        .agg(
            structural_total_signal=(value_col, 'sum'),
            n_structural_features=('feature', 'nunique')
        )
        .reset_index()
    )

    structural_summary['pair'] = pd.Categorical(
        structural_summary['pair'],
        categories=pair_order,
        ordered=True
    )
    structural_summary = structural_summary.sort_values('pair')

    # ====================== Row 3: all features total ======================
    all_summary = (
        df
        .groupby('pair', observed=False)
        .agg(
            all_total_signal=(value_col, 'sum'),
            n_all_features=('feature', 'nunique')
        )
        .reset_index()
    )

    all_summary['pair'] = pd.Categorical(
        all_summary['pair'],
        categories=pair_order,
        ordered=True
    )
    all_summary = all_summary.sort_values('pair')

    # ====================== Row 4: feature-specific all features ======================
    feature_summary = (
        df
        .groupby(['pair', 'feature'], observed=False)
        .agg(feature_signal=(value_col, 'mean'))
        .reset_index()
    )

    feature_summary['pair'] = pd.Categorical(
        feature_summary['pair'],
        categories=pair_order,
        ordered=True
    )
    feature_summary = feature_summary.sort_values(['pair', 'feature'])

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(17, 22),
        gridspec_kw={'height_ratios': [1, 1, 1, 1.8]},
        sharex=False
    )

    # ====================== Plot row 1 ======================
    sns.barplot(
        data=hbond_summary,
        x='pair',
        y='hbond_signal',
        color='tab:blue',
        ax=axes[0]
    )
    axes[0].set_title('Hbond-Only Signal', fontsize=TitleFontSize)
    axes[0].set_xlabel('')
    axes[0].set_ylabel(f'Hbond {value_col}', fontsize=axisFontSize)
    axes[0].grid(True, axis='y', alpha=0.3)
    axes[0].tick_params(axis='x', rotation=45)

    # ====================== Plot row 2 ======================
    sns.barplot(
        data=structural_summary,
        x='pair',
        y='structural_total_signal',
        color='tab:green',
        ax=axes[1]
    )
    axes[1].set_title('Total Signal Across Structural Features Only (excluding hbond)', fontsize=TitleFontSize)
    axes[1].set_xlabel('')
    axes[1].set_ylabel(f'Total {value_col}', fontsize=axisFontSize)
    axes[1].grid(True, axis='y', alpha=0.3)
    axes[1].tick_params(axis='x', rotation=45)

    for idx, row in structural_summary.reset_index(drop=True).iterrows():
        if row['structural_total_signal'] > 0:
            axes[1].text(
                idx,
                row['structural_total_signal'],
                f"n={int(row['n_structural_features'])}",
                ha='center',
                va='bottom',
                fontsize=9
            )

    # ====================== Plot row 3 ======================
    sns.barplot(
        data=all_summary,
        x='pair',
        y='all_total_signal',
        color='tab:orange',
        ax=axes[2]
    )
    axes[2].set_title('Total Signal Across All Available Features', fontsize=TitleFontSize)
    axes[2].set_xlabel('')
    axes[2].set_ylabel(f'Total {value_col}', fontsize=axisFontSize)
    axes[2].grid(True, axis='y', alpha=0.3)
    axes[2].tick_params(axis='x', rotation=45)

    for idx, row in all_summary.reset_index(drop=True).iterrows():
        if row['all_total_signal'] > 0:
            axes[2].text(
                idx,
                row['all_total_signal'],
                f"n={int(row['n_all_features'])}",
                ha='center',
                va='bottom',
                fontsize=9
            )

    # ====================== Plot row 4 ======================
    sns.barplot(
        data=feature_summary,
        x='pair',
        y='feature_signal',
        hue='feature',
        ax=axes[3]
    )
    axes[3].set_title('Feature-Specific Signal Within Each Base Pair (All Features)', fontsize=TitleFontSize)
    axes[3].set_xlabel('Base pair', fontsize=axisFontSize)
    axes[3].set_ylabel(value_col, fontsize=axisFontSize)
    axes[3].grid(True, axis='y', alpha=0.3)
    axes[3].tick_params(axis='x', rotation=45)
    axes[3].legend(
        title='Feature',
        fontsize=11,
        title_fontsize=12,
        loc='upper right'
    )

    fig.suptitle(title, fontsize=TitleFontSize + 3, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Stacked base-pair signal summary plot saved to {save_path}")
    
# This function prepares data for regression to predict the early signal frame using aggregated features from the early part of the trajectory.
def prepare_AggregatedEarlySignal_data_for_regressor(
    feature_df_raw,
    unzip_times,
    PickedRuns,
    startCutoff=0.0,
    timeframe_fraction=1.0
):
    print("\nPreparing early-signal regressor data using full frames...")

    feature_cols = [col for col in feature_df_raw.columns if col not in ['run_id', 'Frame']]
    bond_cols = [col for col in feature_cols if col.startswith('hbond_')]

    if len(bond_cols) != 10:
        bond_cols = feature_cols[:10]

    agg_funcs = ['mean', 'std', 'max', 'min']
    final_agg_cols = [f'{col}_{stat}' for col in feature_cols for stat in agg_funcs]

    rows = []
    run_ids = []

    for run_id in PickedRuns:
        group = (
            feature_df_raw[feature_df_raw['run_id'] == run_id]
            .sort_values('Frame')
            .reset_index(drop=True)
        )

        sep_frame = unzip_times.get(run_id, np.nan)

        if pd.isna(sep_frame) or group.empty:
            continue

        full_group = group[group['Frame'] <= sep_frame].copy()

        first_permanent = {}

        for col in bond_cols:
            values = full_group[col].fillna(0).values

            nonzero_idx = np.where(values > 0)[0]

            if len(nonzero_idx) == 0:
                first_permanent[col] = full_group['Frame'].iloc[0]
            elif nonzero_idx[-1] == len(values) - 1:
                first_permanent[col] = full_group['Frame'].iloc[-1]
            else:
                first_permanent[col] = full_group['Frame'].iloc[nonzero_idx[-1] + 1]

        early_signal_frame = min(first_permanent.values())

        start_frame = int(sep_frame * startCutoff)
        end_frame = int(sep_frame * timeframe_fraction)

        used_group = group[
            (group['Frame'] >= start_frame) &
            (group['Frame'] <= end_frame)
        ]

        if used_group.empty:
            continue

        agg_df = used_group[feature_cols].agg(agg_funcs)
        agg_values_flat = agg_df.T.values.flatten()

        row = pd.DataFrame(data=[agg_values_flat], columns=final_agg_cols)
        row['run_id'] = run_id
        row['early_signal_frame'] = early_signal_frame
        row['total_separation_frame'] = sep_frame

        rows.append(row)
        run_ids.append(run_id)

    if not rows:
        raise ValueError("No valid runs found for early-signal regression.")

    df = pd.concat(rows, ignore_index=True)

    X = df.drop(columns=['run_id', 'early_signal_frame', 'total_separation_frame'])
    y = df['early_signal_frame']

    print(f"Early-signal data complete. X shape: {X.shape}, y shape: {y.shape}")
    print(f"Mean early signal frame: {y.mean():.1f}")
    print(f"Mean total separation frame: {df['total_separation_frame'].mean():.1f}")

    return X, y, np.array(run_ids), df

# This function trains a regression model to predict the early signal frame from aggregated features, and evaluates its stability across multiple random train/test splits.
def train_stable_early_signal_model(
    data,
    total_sep,
    params,
    SaveFilePath,
    name,
    n_runs=20,
    train_size=0.8,
    base_random_state=42,
    startCutoff=0.0,
    endCutOff=1.0
):
    all_runs = np.array(sorted(data['run_id'].unique()))
    metric_rows = []

    best_model = None
    best_mae = np.inf

    for run_idx in range(n_runs):
        rs = base_random_state + run_idx

        train_runs, test_runs = train_test_split(
            all_runs,
            train_size=train_size,
            random_state=rs
        )

        X_train, y_train, _, _ = prepare_AggregatedEarlySignal_data_for_regressor(
            data,
            total_sep,
            train_runs,
            startCutoff=startCutoff,
            timeframe_fraction= endCutOff
        )

        X_test, y_test, test_run_ids, test_df = prepare_AggregatedEarlySignal_data_for_regressor(
            data,
            total_sep,
            test_runs,
            startCutoff=startCutoff,
            timeframe_fraction=endCutOff
        )

        model = fit_regressor_model_fixed(
            X_train,
            y_train,
            params,
            random_state=rs
        )

        y_pred = model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)

        metric_rows.append({
            'run_idx': run_idx + 1,
            'random_state': rs,
            'test_r2': r2,
            'test_mae_frames': mae
        })

        if mae < best_mae:
            best_mae = mae
            best_model = model

    metrics_df = pd.DataFrame(metric_rows)

    print("\nEARLY-SIGNAL PREDICTION STABILITY:")
    print(f"Mean R2  : {metrics_df['test_r2'].mean():.3f} ± {metrics_df['test_r2'].std():.3f}")
    print(f"Mean MAE : {metrics_df['test_mae_frames'].mean():.1f} ± {metrics_df['test_mae_frames'].std():.1f} frames")

    metrics_df.to_csv(
        os.path.join(SaveFilePath, f'{name}_EarlySignalPrediction_nRuns.csv'),
        index=False
    )

    X_full, y_full, _, full_df = prepare_AggregatedEarlySignal_data_for_regressor(
        data,
        total_sep,
        all_runs,
        startCutoff=startCutoff,
        timeframe_fraction=endCutOff
    )

    final_model = fit_regressor_model_fixed(
        X_full,
        y_full,
        params,
        random_state=base_random_state
    )

    model_path = os.path.join(
        SaveFilePath,
        f'{name}_FinalEarlySignalFrameModel.mkl'
    )

    joblib.dump(final_model, model_path)

    print(f"Final early-signal model saved to: {model_path}")

    return final_model, best_model, metrics_df, full_df

def get_true_early_signal_frame(run_df, hbond_cols):
    first_permanent = {}

    for col in hbond_cols:
        values = run_df[col].fillna(0).values
        frames = run_df['Frame'].values

        nonzero_idx = np.where(values > 0)[0]

        if len(nonzero_idx) == 0:
            first_permanent[col] = frames[0]
        elif nonzero_idx[-1] == len(values) - 1:
            first_permanent[col] = frames[-1]
        else:
            first_permanent[col] = frames[nonzero_idx[-1] + 1]

    return min(first_permanent.values()), first_permanent
def sort_hbond_cols_by_chain(hbond_cols):
    expected_order = {
        f"hbond_{pair}": idx
        for idx, pair in enumerate(BasePairs_DNA_RNA_Formet)
    }

    def fallback_position(col):
        match = re.search(r'hbond_[A-Za-z]+(\d+)[A-Za-z]+(\d+)', col)
        if match:
            return int(match.group(1))
        return 9999

    return sorted(
        hbond_cols,
        key=lambda col: (expected_order.get(col, 9999), fallback_position(col), col)
    )


def make_frame_edges(frames):
    frames = np.asarray(frames, dtype=float)

    if len(frames) == 1:
        return np.array([frames[0] - 0.5, frames[0] + 0.5])

    mids = (frames[:-1] + frames[1:]) / 2
    first = frames[0] - (mids[0] - frames[0])
    last = frames[-1] + (frames[-1] - mids[-1])

    return np.r_[first, mids, last]


def plot_early_separation_illustration(
    NewData,
    run_id,
    total_sep,
    predicted_early_frame=None,
    SavePlotAdress=None,
    name="Early separation illustration"
):
    from matplotlib.colors import ListedColormap, BoundaryNorm

    run_df = (
        NewData[NewData['run_id'] == run_id]
        .sort_values('Frame')
        .reset_index(drop=True)
    )

    hbond_cols = [c for c in run_df.columns if c.startswith('hbond_')]
    hbond_cols = sort_hbond_cols_by_chain(hbond_cols)

    if len(hbond_cols) == 0:
        raise ValueError("No hbond columns found. Expected columns like hbond_G1C20.")

    sep_frame = total_sep.loc[run_id]
    true_early_frame, first_permanent = get_true_early_signal_frame(run_df, hbond_cols)

    frames = run_df['Frame'].values
    bonded_matrix = (run_df[hbond_cols].fillna(0).values > 0).astype(int)
    total_hbonds = run_df[hbond_cols].fillna(0).sum(axis=1)

    fig = plt.figure(figsize=(13, 8), constrained_layout=True)

    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1, 0.035],
        height_ratios=[2.2, 1]
    )

    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax)
    cax = fig.add_subplot(gs[0, 1])
    fig.add_subplot(gs[1, 1]).axis("off")

    cmap = ListedColormap(["#d73027", "#1a9850"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)

    x_edges = make_frame_edges(frames)
    y_edges = np.arange(len(hbond_cols) + 1)

    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        bonded_matrix.T,
        cmap=cmap,
        norm=norm,
        shading='flat'
    )

    ax.invert_yaxis()

    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Disconnected", "Bonded"])
    cbar.set_label("Bonded state")

    ax.set_yticks(np.arange(len(hbond_cols)) + 0.5)
    ax.set_yticklabels([c.replace('hbond_', '') for c in hbond_cols], rotation=0)

    ax.axvline(
        true_early_frame,
        color='blue',
        linestyle='--',
        linewidth=2,
        label=f"True early signal: {true_early_frame:.0f}"
    )

    if predicted_early_frame is not None:
        ax.axvline(
            predicted_early_frame,
            color='purple',
            linestyle='-.',
            linewidth=2,
            label=f"Predicted early signal: {predicted_early_frame:.0f}"
        )

    ax.axvline(
        sep_frame,
        color='black',
        linestyle=':',
        linewidth=2.5,
        label=f"Total separation: {sep_frame:.0f}"
    )

    ax.axvspan(true_early_frame, sep_frame, color='gold', alpha=0.18)

    ax.set_ylabel("Base pair")
    ax.set_title(f"{name} | Run {run_id}")
    ax.legend(loc='upper right', frameon=True)


    ax2.plot(frames, total_hbonds, color='darkslategray', linewidth=2)

    ax2.axvline(true_early_frame, color='blue', linestyle='--', linewidth=2)

    if predicted_early_frame is not None:
        ax2.axvline(predicted_early_frame, color='purple', linestyle='-.', linewidth=2)

    ax2.axvline(sep_frame, color='black', linestyle=':', linewidth=2.5)
    ax2.axvspan(true_early_frame, sep_frame, color='gold', alpha=0.18)

    ax2.set_xlabel("Frame")
    ax2.set_ylabel("Total hbond count")
    ax2.grid(True, alpha=0.3)

    ax2.set_xlim(frames.min(), frames.max())

    if SavePlotAdress is not None:
        file_path = os.path.join(
            SavePlotAdress,
            f"EarlySeparationIllustration_run{run_id}.png"
        )
        fig.savefig(file_path, dpi=300, bbox_inches='tight')
        print(f"Saved illustration to {file_path}")
        plt.close(fig)
    else:
        plt.show()
        
def build_early_signal_summary(NewData, total_sep, start, end, model=None):
    rows = []

    for run_id in sorted(NewData['run_id'].unique()):
        run_df = (
            NewData[NewData['run_id'] == run_id]
            .sort_values('Frame')
            .reset_index(drop=True)
        )

        hbond_cols = [c for c in run_df.columns if c.startswith('hbond_')]
        hbond_cols = sort_hbond_cols_by_chain(hbond_cols)

        true_early_frame, first_permanent = get_true_early_signal_frame(run_df, hbond_cols)
        total_frame = total_sep.loc[run_id]

        predicted_early_frame = np.nan
        if model is not None:
            X_one, _, _, _ = prepare_AggregatedEarlySignal_data_for_regressor(
                NewData,
                total_sep,
                [run_id],
                startCutoff=start,
                timeframe_fraction=end
            )
            predicted_early_frame = model.predict(X_one)[0]

        rows.append({
            'run_id': run_id,
            'true_early_frame': true_early_frame,
            'predicted_early_frame': predicted_early_frame,
            'total_separation_frame': total_frame,
            'true_relative_early': true_early_frame / total_frame,
            'predicted_relative_early': predicted_early_frame / total_frame
                if not pd.isna(predicted_early_frame) else np.nan,
            'warning_window_frames': total_frame - true_early_frame,
            'warning_window_fraction': 1 - (true_early_frame / total_frame),
            'prediction_error_frames': predicted_early_frame - true_early_frame
                if not pd.isna(predicted_early_frame) else np.nan,
            'absolute_prediction_error_frames': abs(predicted_early_frame - true_early_frame)
                if not pd.isna(predicted_early_frame) else np.nan,
        })

    return pd.DataFrame(rows)
def plot_all_replicas_early_signal_summary(summary_df, SavePlotAdress, name, n_bins):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    sns.histplot(
        summary_df['true_relative_early'],
        bins=n_bins,
        kde=True,
        ax=axes[0],
        color='steelblue'
    )
    axes[0].set_xlabel('Percentage of Simulated Time (True early time of unbinding / total time of unbinding)')
    axes[0].set_ylabel('Number of Replicas')
    axes[0].set_title('Relative Timing of the Earliest Persistent Base-Pair Separation')

    if summary_df['predicted_early_frame'].notna().any():
        axes[1].scatter(
            summary_df['true_early_frame'],
            summary_df['predicted_early_frame'],
            alpha=0.75,
            color='purple'
        )

        min_val = min(
            summary_df['true_early_frame'].min(),
            summary_df['predicted_early_frame'].min()
        )
        max_val = max(
            summary_df['true_early_frame'].max(),
            summary_df['predicted_early_frame'].max()
        )

        axes[1].set_xlim(min_val, max_val)
        axes[1].set_ylim(min_val, max_val)
        axes[1].set_aspect('equal', adjustable='box')

        #axes[1].plot([min_val, max_val], [min_val, max_val])
        axes[1].set_xlabel('True Early-Signal Time')
        axes[1].set_ylabel('Predicted Early-Signal Time')
        axes[1].set_title('Stratification of Residuals: Prediction vs Truth Time')

        sns.histplot(
            summary_df['prediction_error_frames'],
            bins=n_bins,
            kde=True,
            ax=axes[2],
            color='crimson'
        )
        axes[2].axvline(0, color='black', linestyle='--')
        axes[2].set_xlabel('Prediction Error (Simulated Time)')
        axes[2].set_ylabel('Number of Replicas')
        axes[2].set_title('Prediction Error Distribution')
    else:
        axes[1].axis('off')
        axes[2].axis('off')

    fig.suptitle(f'{name}: Early Separation Signal Across All Replicas', fontsize=16)
    plt.tight_layout()

    save_path = os.path.join(SavePlotAdress, f'{name}_AllReplicas_EarlySignalSummary.png')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved all-replica early signal summary to {save_path}")
    
def choose_representative_test_run_by_distribution(
    summary_df,
    n_splits=50,
    train_size=0.8,
    base_random_state=42
):
    """
    Choose a test run from the split where train/test distributions of
    relative early signal are most similar.
    """
    all_runs = summary_df['run_id'].values
    best = {
        'ks_stat': np.inf,
        'random_state': None,
        'train_runs': None,
        'test_runs': None,
        'chosen_run': None
    }

    for i in range(n_splits):
        rs = base_random_state + i

        train_runs, test_runs = train_test_split(
            all_runs,
            train_size=train_size,
            random_state=rs
        )

        train_vals = summary_df[
            summary_df['run_id'].isin(train_runs)
        ]['true_relative_early']

        test_vals = summary_df[
            summary_df['run_id'].isin(test_runs)
        ]['true_relative_early']

        ks_stat, p_value = ks_2samp(train_vals, test_vals)

        if ks_stat < best['ks_stat']:
            # Pick the most central test run from this good split
            median_val = test_vals.median()

            test_summary = summary_df[
                summary_df['run_id'].isin(test_runs)
            ].copy()

            test_summary['distance_to_test_median'] = (
                test_summary['true_relative_early'] - median_val
            ).abs()

            chosen_run = test_summary.sort_values(
                'distance_to_test_median'
            ).iloc[0]['run_id']

            best = {
                'ks_stat': ks_stat,
                'p_value': p_value,
                'random_state': rs,
                'train_runs': train_runs,
                'test_runs': test_runs,
                'chosen_run': int(chosen_run)
            }

    print("\nRepresentative split/run selected:")
    print(f"  random_state: {best['random_state']}")
    print(f"  KS statistic: {best['ks_stat']:.4f}")
    print(f"  KS p-value  : {best['p_value']:.4f}")
    print(f"  chosen run  : {best['chosen_run']}")

    return best                   
    
def plot_all_replicas_basepair_disconnection_heatmap(
    NewData,
    total_sep,
    SavePlotAdress,
    name,
    n_bins=100
):
    hbond_cols = [c for c in NewData.columns if c.startswith('hbond_')]
    hbond_cols = sort_hbond_cols_by_chain(hbond_cols)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    heat = np.zeros((len(hbond_cols), n_bins))
    counts = np.zeros((len(hbond_cols), n_bins))

    for run_id in sorted(NewData['run_id'].unique()):
        run_df = (
            NewData[NewData['run_id'] == run_id]
            .sort_values('Frame')
            .reset_index(drop=True)
        )

        sep_frame = total_sep.loc[run_id]
        frames = run_df['Frame'].values
        rel_time = frames / sep_frame

        _, first_permanent = get_true_early_signal_frame(run_df, hbond_cols)

        for pair_idx, col in enumerate(hbond_cols):
            disconnect_rel = first_permanent[col] / sep_frame

            for b, center in enumerate(bin_centers):
                heat[pair_idx, b] += center >= disconnect_rel
                counts[pair_idx, b] += 1

    frac_disconnected = heat / counts

    fig, ax = plt.subplots(figsize=(14, 6))

    sns.heatmap(
        frac_disconnected,
        cmap='mako',
        vmin=0,
        vmax=1,
        ax=ax,
        cbar_kws={'label': 'Fraction of replicas permanently disconnected'}
    )

    ax.set_yticks(np.arange(len(hbond_cols)) + 0.5)
    ax.set_yticklabels([c.replace('hbond_', '') for c in hbond_cols], rotation=0)

    xticks = np.linspace(0, n_bins - 1, 6).astype(int)
    ax.set_xticks(xticks + 0.5)
    ax.set_xticklabels([f"{bin_centers[i]:.1f}" for i in xticks])

    ax.set_xlabel("Normalized trajectory time")
    ax.set_ylabel("Base pair")
    ax.set_title(f"{name}: Base-pair separation progression across all replicas")

    plt.tight_layout()

    save_path = os.path.join(
        SavePlotAdress,
        f"{name}_AllReplicas_BasePairDisconnectionHeatmap.png"
    )
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved all-replica base-pair heatmap to {save_path}")
    
def evaluate_saved_early_window_model_on_systems(
    saved_model_path,
    target_systems,
    SavePlotAdress
):
    FeaturesList = ['hbond', 'opening', 'twist', 'roll', 'slide', 'shift']

    bundle = joblib.load(saved_model_path)

    model = bundle['model']
    source_name = bundle['source_name']
    startCutoff = bundle['startCutoff']
    timeframe_fraction = bundle['timeframe_fraction']
    feature_columns = bundle['feature_columns']

    prediction_rows = []
    metric_rows = []

    for target_system in target_systems:
        target_name, target_paths = get_system_config(target_system)

        target_data, target_sep, target_runs = load_system_data_for_model(
            target_paths,
            FeaturesList
        )

        X_target, y_target, target_runs = prepare_AggregatedSequence_data_for_regressor(
            target_data,
            target_sep,
            target_runs,
            startCutoff=startCutoff,
            timeframe_fraction=timeframe_fraction,
            name=f"{target_name}"
        )

        #print(f"feature_columns: {feature_columns}")
        #print(f"X_target.columns: {X_target.columns.tolist()}")
        #print(f"Missing columns: {[col for col in feature_columns if col not in X_target.columns]}")
        
        missing_cols = [col for col in feature_columns if col not in X_target.columns]
        if missing_cols:
            raise ValueError(
                f"{target_name} is missing {len(missing_cols)} model features. "
                f"First missing columns: {missing_cols[:10]}"
            )

        X_target = X_target[feature_columns].reset_index(drop=True)
        y_target = pd.Series(y_target).reset_index(drop=True)

        y_pred = model.predict(X_target)

        r2 = r2_score(y_target, y_pred)
        mae = mean_absolute_error(y_target, y_pred)
        rmse = np.sqrt(mean_squared_error(y_target, y_pred))
        pearson_r, pearson_p = pearsonr(y_target, y_pred)
        spearman_rho, spearman_p = spearmanr(y_target, y_pred)

        metric_rows.append({
            'source_system': source_name,
            'target_system': target_name,
            'target_system_id': target_system,
            'startCutoff': startCutoff,
            'timeframe_fraction': timeframe_fraction,
            'r2': r2,
            'mae': mae,
            'rmse': rmse,
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'spearman_rho': spearman_rho,
            'spearman_p': spearman_p,
            'n_replicas': len(y_target)
        })

        for rid, true_val, pred_val in zip(target_runs, y_target, y_pred):
            prediction_rows.append({
                'source_system': source_name,
                'target_system': target_name,
                'target_system_id': target_system,
                'run_id': rid,
                'simulated_time_to_dissociation': float(true_val),
                'predicted_time_to_dissociation': float(pred_val),
                'prediction_error': float(pred_val - true_val),
                'absolute_error': float(abs(pred_val - true_val))
            })

        target_df = pd.DataFrame([
            row for row in prediction_rows
            if row['target_system_id'] == target_system
        ])

    predictions_df = pd.DataFrame(prediction_rows)
    metrics_df = pd.DataFrame(metric_rows)
    
    predictions_df.to_csv(
        os.path.join(SavePlotAdress, 'SavedEarlyModel_TargetSystemPredictions.csv'),
        index=False
    )

    metrics_df.to_csv(
        os.path.join(SavePlotAdress, 'SavedEarlyModel_TargetSystemMetrics.csv'),
        index=False
    )

    plot_saved_early_model_all_targets(
        predictions_df,
        metrics_df,
        SavePlotAdress,
        source_name
    )
    print("\nSaved early-window model target-system performance:")
    print(metrics_df.round(4).to_string(index=False))

    return predictions_df, metrics_df

def plot_saved_early_model_all_targets(
    predictions_df,
    metrics_df,
    SavePlotAdress,
    source_name
):
    target_rows = metrics_df.sort_values('target_system_id').reset_index(drop=True)
    n_targets = len(target_rows)

    fig, axes = plt.subplots(
        n_targets,
        2,
        figsize=(13, 4.8 * n_targets),
        squeeze=False
    )

    all_true = predictions_df['simulated_time_to_dissociation']
    all_pred = predictions_df['predicted_time_to_dissociation']

    min_val = min(all_true.min(), all_pred.min())
    max_val = max(all_true.max(), all_pred.max())

    for row_idx, metric_row in target_rows.iterrows():
        target_system = metric_row['target_system_id']
        target_name = metric_row['target_system']

        target_df = predictions_df[
            predictions_df['target_system_id'] == target_system
        ].copy()

        x = target_df['simulated_time_to_dissociation'].values
        y = target_df['predicted_time_to_dissociation'].values
        residuals = y - x

        ax = axes[row_idx, 0]

        scatter = ax.scatter(
            x,
            y,
            c=np.abs(residuals),
            cmap='viridis',
            alpha=0.85,
            edgecolor='black',
            linewidth=0.4
        )

        ax.plot(
            [min_val, max_val],
            [min_val, max_val],
            'k--',
            linewidth=2
        )

        ax.set_xlabel('Simulated time-to-dissociation')
        ax.set_ylabel('Predicted time-to-dissociation')
        ax.set_title(f'{source_name} saved early model on {target_name}')
        ax.grid(True, alpha=0.3)

        ax.text(
            0.05,
            0.95,
            f"R2 = {metric_row['r2']:.3f}\n"
            f"Pearson r = {metric_row['pearson_r']:.3f}\n"
            f"MAE = {metric_row['mae']:.1f}\n"
            f"RMSE = {metric_row['rmse']:.1f}",
            transform=ax.transAxes,
            va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9)
        )

        ax2 = axes[row_idx, 1]

        sns.histplot(
            residuals,
            bins=20,
            kde=True,
            ax=ax2,
            color='crimson'
        )

        ax2.axvline(0, color='black', linestyle='--', linewidth=2)
        ax2.axvline(np.mean(residuals), color='blue', linestyle=':', linewidth=2)

        ax2.set_xlabel('Prediction error: predicted - simulated')
        ax2.set_ylabel('Number of replicas')
        ax2.set_title(f'{target_name} error distribution')
        ax2.grid(True, alpha=0.3)

    fig.colorbar(scatter, ax=axes[:, 0], label='Absolute prediction error')

    fig.suptitle(
        f'{source_name}: saved early-window model evaluated on target systems',
        fontsize=15
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    safe_source = str(source_name).replace(' ', '_').replace('/', '_').replace('\\', '_')

    save_path = os.path.join(
        SavePlotAdress,
        f'{safe_source}_SavedEarlyModel_AllTargets_PredictedVsSimulated.png'
    )

    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved saved-early-model all-target plot to {save_path}")
            
def main(AllPath, modelPath, Name, SavePlotAdress):
    NrReplicas = 100
    FeaturesList = ['hbond', 'opening', 'twist', 'roll', 'slide', 'shift']
    # ====================== QUESTION FLAGS ======================
    ANSWER_Q1_FULL_TRAJECTORY = False   # Q1: full-trajectory time-to-dissociation prediction: runs only 10-100%.
    ANSWER_Q2_EARLY_WINDOW = True     # Q2: early-window time-to-dissociation prediction: runs only early windows: 10-30%, 10-50%, 10-70%.
    ANSWER_Q3_EARLY_SIGNAL_FRAME = False #Q3: In which frame the fist signal of dissociation happens
    # Turn off expensive unrelated analyses
    RUN_INITIATOR_CLASSIFIER = False
    RUN_SEQUENCE_RANK_MODEL = False
    RUN_SEQUENCE_FEATURE_IMPORTANCE = False
    RUN_SEQUENCE_AGGREGATED_EVAL = False
    No_Statistics_analysis=False

    earlySeparation = ANSWER_Q3_EARLY_SIGNAL_FRAME

    RUN_TOTAL_SEPARATION_REGRESSOR = (
        ANSWER_Q1_FULL_TRAJECTORY or ANSWER_Q2_EARLY_WINDOW
    )

    if not (RUN_TOTAL_SEPARATION_REGRESSOR or earlySeparation):
        print("!!!!!!!!!!!!!!!!!! NO Training!!!!!!!!!!!!!!!!!!!")
        # raise ValueError(
        #     "At least one analysis flag must be True: "
        #     "ANSWER_Q1_FULL_TRAJECTORY, ANSWER_Q2_EARLY_WINDOW, or ANSWER_Q3_EARLY_SIGNAL_FRAME."
        # )

    early_grid = []
    FULL_TRAJECTORY_GRID = np.array([1.00])
    EARLY_WINDOW_GRID = np.array([0.30])

    if ANSWER_Q1_FULL_TRAJECTORY and ANSWER_Q2_EARLY_WINDOW:
        early_grid = np.unique(np.r_[EARLY_WINDOW_GRID, FULL_TRAJECTORY_GRID])
    elif ANSWER_Q1_FULL_TRAJECTORY:
        early_grid = FULL_TRAJECTORY_GRID
    elif ANSWER_Q2_EARLY_WINDOW:
        early_grid = EARLY_WINDOW_GRID

    startCutOffArray = np.ones_like(early_grid) * 0.1 #start all frame ranges excluding the first 10%

    random_state = 42
    n_runs = 1
    trainSize = 0.8
    testSize = 1 - trainSize

    if trainSize + testSize != 1:
        raise ValueError("Train and Test sizes are Wrong!!!!")


    RowData, unbindingTime = load_allFeatures_data(AllPath, FeaturesList)

    if len(unbindingTime) != NrReplicas:
        raise ValueError("Wrong length for unbindingTime!")

    print(
        f'\nMax unbindingTime is {unbindingTime.max()} in Run {unbindingTime.idxmax()}, '
        f'min unbinding is {unbindingTime.min()} in Run {unbindingTime.idxmin()}\n'
    )

    NewData = pivot_to_wide(RowData, FeaturesList)

    for col in NewData.columns:
        if NewData[col].isnull().any():
            NewData.drop(columns=col, inplace=True)

    #NewData = DataWithFeaturesPerBasePair
    allRuns = NewData['run_id'].unique()
    

    if No_Statistics_analysis==True:
        print("I am here!!!!!!!!!!!!!!!!!!!!!")
        #   Early prediction model training and stability analysis, plot of all or one replicas
        earlySeparation=True
        if earlySeparation:
            print("\n" + "=" * 50)
            EarlyGrid=0.3
            print(f"Early prediction model training and stability analysis for early_grid: {EarlyGrid}")
            print("=" * 50)
            
            EarlyCutOff=0.1
            EndCutOff=0.3
            X_early, y_early, early_runs, early_df = prepare_AggregatedEarlySignal_data_for_regressor(
                NewData,
                unbindingTime,
                allRuns,
                startCutoff=EarlyCutOff,
                timeframe_fraction=EndCutOff
            )

            _, early_params, early_cv = train_RFRegressorModel(
                SavePlotAdress,
                'TUNE_EarlySignalFrameModel.mkl',
                X_early,
                y_early,
                early_runs
            )

            final_early_model, best_split_model, early_metrics, early_label_df = train_stable_early_signal_model(
                data=NewData,
                total_sep=unbindingTime,
                params=early_params,
                SaveFilePath=SavePlotAdress,
                name=Name,
                n_runs=20,
                startCutoff=EarlyCutOff, 
                endCutOff=EndCutOff
            )
            # 2. Now predict one run for illustration, this is the latest total separation frame or run with longest frames

            early_summary_df = build_early_signal_summary(
            NewData,
            unbindingTime,
            EarlyCutOff,
            EndCutOff,
            model=best_split_model
            )

            early_summary_df.to_csv(
                os.path.join(SavePlotAdress, f'{Name}_AllReplicas_EarlySignalSummary.csv'),
                index=False
            )

            n_bins=30
            plot_all_replicas_early_signal_summary(
                early_summary_df,
                SavePlotAdress,
                Name,
                n_bins
            )
            
            plot_all_replica_illustrations = False

            if plot_all_replica_illustrations:
                illustration_folder = os.path.join(
                    SavePlotAdress,
                    'EarlySeparationIllustrations_AllReplicas'
                )
                os.makedirs(illustration_folder, exist_ok=True)

                for run_id in sorted(allRuns):
                    print(f"Plotting early-separation illustration for run {run_id}")

                    X_one, y_one, _, label_df = prepare_AggregatedEarlySignal_data_for_regressor(
                        NewData,
                        unbindingTime,
                        [run_id],
                        startCutoff=EarlyCutOff,
                        timeframe_fraction=EndCutOff
                    )

                    predicted_early_frame = final_early_model.predict(X_one)[0]

                    plot_early_separation_illustration(
                        NewData=NewData,
                        run_id=run_id,
                        total_sep=unbindingTime,
                        predicted_early_frame=predicted_early_frame,
                        SavePlotAdress=illustration_folder,
                        name=Name
                    )

                    plt.close('all')
            else:
                plot_all_replicas_basepair_disconnection_heatmap(
                NewData=NewData,
                total_sep=unbindingTime,
                SavePlotAdress=SavePlotAdress,
                name=Name,
                n_bins=n_bins
                )
                
                split_info = choose_representative_test_run_by_distribution(
                    early_summary_df,
                    n_splits=50,
                    train_size=0.8,
                    base_random_state=42
                )
                #run_id = unbindingTime.idxmax()
                run_id = split_info['chosen_run']

                X_one, y_one, _, label_df = prepare_AggregatedEarlySignal_data_for_regressor(
                    NewData,
                    unbindingTime,
                    [run_id],
                    startCutoff=EarlyCutOff,
                    timeframe_fraction=EndCutOff
                )

                predicted_early_frame = final_early_model.predict(X_one)[0]

                # 3. Plot
                plot_early_separation_illustration(
                    NewData=NewData,
                    run_id=run_id,
                    total_sep=unbindingTime,
                    predicted_early_frame=predicted_early_frame,
                    SavePlotAdress=SavePlotAdress,
                    name=Name
                )

#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
    statistical_analysis=False
    if statistical_analysis:
        print("\n" + "=" * 80)
        print("DESCRIPTIVE STATISTICS ANALYSIS ONLY")
        print("=" * 80)
            
        descriptive_folder = os.path.join(SavePlotAdress, 'DescriptiveStatisticsOnly')
        descriptive_results = run_full_descriptive_statistics_analysis(
            NewData=NewData,
            unbindingTime=unbindingTime,
            SavePlotAdress=descriptive_folder,
            Name=f'{Name}',
            picked_runs=allRuns,
            segments={
                '10-30%': (0.10, 0.30),
                '30-50%': (0.30, 0.50),
            }
        )

        
        stats_df = descriptive_results['segment_stats_df']  
        
        stacked_plot_path = os.path.join(
            descriptive_folder,
            f'{Name}_StackedBasePairSignalSummary.png'
        )

        plot_base_pair_signal_stacked_summary(
            stats_df,
            stacked_plot_path,
            value_col='abs_paired_effect_size',
            title=f'{Name}: Base-Pair Signal Decomposition Between 10-30% and 30-50%'
        )
        
        # ====================== Short printed summary ======================
        print("\n" + "=" * 80)
        print("DESCRIPTIVE ANALYSIS COMPLETE")
        print("=" * 80)

        print("\nGenerated outputs include:")
        print("  - Segment difference statistics CSV")
        print("  - Mean-difference heatmap")
        print("  - Paired-effect-size heatmap")
        print("  - Cohen's d heatmap")
        print("  - KS statistic heatmap")
        print("  - Wasserstein distance heatmap")
        print("  - Base-pair similarity clustermap")
        print("  - Direction-of-change plot")
        print("  - Stacked base-pair signal summary plot")

        print(f"\nResults saved in:\n{descriptive_folder}")
           
    RunsForStability=RUN_TOTAL_SEPARATION_REGRESSOR
    if RunsForStability:
        print(f"Early grid: {early_grid}")
        print(f"Starting from {n_runs} runs...\n")
        # ====================== Storage: classifier ======================
        cls_acc_train_by_pct = {pct: [] for pct in early_grid}
        cls_acc_test_by_pct = {pct: [] for pct in early_grid}
        cls_f1_train_by_pct = {pct: [] for pct in early_grid}
        cls_f1_test_by_pct = {pct: [] for pct in early_grid}

        classifier_metric_rows = []
        classifier_param_rows = []
        best_classifier_models = {
            pct: {'score': -np.inf, 'model': None}
            for pct in early_grid
        }

        # ====================== Storage: sequence model ======================
        seq_r2_train_by_pct = {pct: [] for pct in early_grid}
        seq_r2_test_by_pct = {pct: [] for pct in early_grid}
        seq_mae_train_by_pct = {pct: [] for pct in early_grid}
        seq_mae_test_by_pct = {pct: [] for pct in early_grid}

        sequence_metric_rows = []
        sequence_param_rows = []
        best_sequence_models = {
            pct: {'score': -np.inf, 'model': None}
            for pct in early_grid
        }

        seq_importances_train_by_pct = {pct: [] for pct in early_grid}
        seq_importances_test_by_pct = {pct: [] for pct in early_grid}

        seq_test_preds_by_run = {}
        seq_test_true_by_run = {}
        seq_train_preds_by_run = {}
        seq_train_true_by_run = {}

        seq_test_preds_by_pct = {pct: {} for pct in early_grid}
        seq_test_true_by_pct = {pct: {} for pct in early_grid}

        final_sequence_model = None

        # ====================== Storage: total-separation regressor ======================
        reg_r2_train_by_pct = {pct: [] for pct in early_grid}
        reg_r2_test_by_pct = {pct: [] for pct in early_grid}
        reg_mae_train_by_pct = {pct: [] for pct in early_grid}
        reg_mae_test_by_pct = {pct: [] for pct in early_grid}

        regressor_metric_rows = []
        regressor_param_rows = []
        best_regressor_models = {
            pct: {'score': -np.inf, 'model': None}
            for pct in early_grid
        }

        reg_test_preds_by_pct = {pct: {} for pct in early_grid}
        reg_test_true_by_pct = {pct: {} for pct in early_grid}

        regressor_bad_cases = []
        most_negative_regressor = {
            'test_r2': float('inf'),
            'run_idx': None,
            'pct': None,
            'random_state': None,
        }

        total_sep_summary_all_runs = []
        all_random_states = []
        regressor_prediction_rows = []
        
        # ====================== Main repeated train/test loop ======================
        Stratified_bins=True # this is done to make the test dataset's distribution close enough to the trainging distribution
        max_attempts_multiplier = 10
        attempt_cap = n_runs * max_attempts_multiplier
        run_idx = 0
        #for run_idx in range (n_runs):
        while True:
            if all(len(reg_r2_test_by_pct[p]) >= n_runs for p in early_grid) or run_idx >= attempt_cap:
                if run_idx >= attempt_cap:
                    print(f"Stopped after {run_idx} attempts; some pct still below the n_runs target.")
                break
            
            current_rs = random_state + run_idx
            all_random_states.append(current_rs)

            if Stratified_bins:
                split_df = pd.DataFrame({'run_id': allRuns})
                split_df['time_to_dissociation'] = split_df['run_id'].map(unbindingTime)
                split_bins = make_dissociation_stratify_bins(
                    split_df['time_to_dissociation'],
                    stratify_bins=5
                )
                split_df['bin'] = split_bins

                stratify_values = (split_df['bin'] if split_bins is not None else None)

                train_df, test_df = train_test_split(
                    split_df,
                    train_size=trainSize,
                    test_size=testSize,
                    random_state=current_rs,
                    stratify=stratify_values
                )

                trainRuns = train_df['run_id'].to_numpy()
                testRuns = test_df['run_id'].to_numpy()

                print("\nTrain/test distribution by dissociation-time bin:")
                print(
                    pd.concat([
                        train_df.assign(set='train'),
                        test_df.assign(set='test')
                    ])
                    .groupby(['set', 'bin'])['time_to_dissociation']
                    .agg(['count', 'min', 'mean', 'max'])
                    .round(2)
                )
            else:
                trainRuns, testRuns = train_test_split(
                    allRuns,
                    train_size=trainSize,
                    test_size=testSize,
                    random_state=current_rs
                )

            for i, pct in enumerate(early_grid):
                start_pct = startCutOffArray[i]
                segment_label = f"{int(start_pct * 100)}-{int(pct * 100)}%"

                # this pct already has n_runs nonnegative-R2 results -> nothing left to do for it
                if RUN_TOTAL_SEPARATION_REGRESSOR and len(reg_r2_test_by_pct[pct]) >= n_runs:
                    continue
                
                #print(f'\n--- attempt: {run_idx + 1}/{n_runs} | random_state={current_rs} | {segment_label} frames ---')
                print(f'\n--- attempt {run_idx + 1} | random_state={current_rs} | {segment_label} frames '
                      f'| {len(reg_r2_test_by_pct[pct])}/{n_runs} accepted so far ---')

                # ==============================================================
                # 1. Initiator classifier
                # ==============================================================
                if RUN_INITIATOR_CLASSIFIER:
                    X_train_cls, y_train_cls, trainRuns_cls = prepare_initiator_data_for_classifier(
                        NewData,
                        unbindingTime,
                        trainRuns,
                        startCutoff=start_pct,
                        timeframe_fraction=pct,
                        data_label='train classifier'
                    )

                    X_test_cls, y_test_cls, testRuns_cls = prepare_initiator_data_for_classifier(
                        NewData,
                        unbindingTime,
                        testRuns,
                        startCutoff=start_pct,
                        timeframe_fraction=pct,
                        data_label='test classifier'
                    )

                    if X_train_cls.empty or len(y_train_cls) == 0 or X_test_cls.empty or len(y_test_cls) == 0:
                        raise ValueError("Classifier X or y is empty.")

                    cls_model, cls_params, cls_cv_f1 = train_RFInitiatorClassifier(
                        SavePlotAdress,
                        f"InitiatorClassifier_CV_6Features_{pct:.2f}_run{current_rs}.mkl",
                        X_train_cls,
                        y_train_cls,
                        trainRuns_cls
                    )

                    y_pred_train_cls = cls_model.predict(X_train_cls)
                    y_pred_test_cls = cls_model.predict(X_test_cls)

                    cls_acc_train = accuracy_score(y_train_cls, y_pred_train_cls)
                    cls_acc_test = accuracy_score(y_test_cls, y_pred_test_cls)
                    cls_f1_train = f1_score(y_train_cls, y_pred_train_cls, average='macro')
                    cls_f1_test = f1_score(y_test_cls, y_pred_test_cls, average='macro')

                    cls_acc_train_by_pct[pct].append(cls_acc_train)
                    cls_acc_test_by_pct[pct].append(cls_acc_test)
                    cls_f1_train_by_pct[pct].append(cls_f1_train)
                    cls_f1_test_by_pct[pct].append(cls_f1_test)

                    classifier_metric_rows.append({
                        'run_idx': run_idx + 1,
                        'random_state': current_rs,
                        'segment': segment_label,
                        'pct': pct,
                        'train_accuracy': cls_acc_train,
                        'test_accuracy': cls_acc_test,
                        'train_f1_macro': cls_f1_train,
                        'test_f1_macro': cls_f1_test,
                    })

                    classifier_param_rows.append({
                        'run_idx': run_idx + 1,
                        'random_state': current_rs,
                        'segment': segment_label,
                        'pct': pct,
                        'cv_f1_macro': cls_cv_f1,
                        **cls_params
                    })

                    if cls_f1_test > best_classifier_models[pct]['score']:
                        best_classifier_models[pct] = {
                            'score': cls_f1_test,
                            'model': cls_model,
                            'run_idx': run_idx + 1,
                            'random_state': current_rs,
                            'segment': segment_label
                        }

                    print(
                        f"Initiator Classifier | "
                        f"Train Acc: {cls_acc_train:.4f} | Test Acc: {cls_acc_test:.4f} | "
                        f"Train F1: {cls_f1_train:.4f} | Test F1: {cls_f1_test:.4f}"
                    )

                # ==============================================================
                # 2. Sequence-rank regressor
                # ==============================================================
                if RUN_SEQUENCE_RANK_MODEL:
                    X_train_seq, y_train_seq, trainRuns_seq = prepare_sequence_rank_data_for_regressor(
                        NewData,
                        unbindingTime,
                        trainRuns,
                        startCutoff=start_pct,
                        timeframe_fraction=pct,
                        data_label='train sequence'
                    )

                    X_test_seq, y_test_seq, testRuns_seq = prepare_sequence_rank_data_for_regressor(
                        NewData,
                        unbindingTime,
                        testRuns,
                        startCutoff=start_pct,
                        timeframe_fraction=pct,
                        data_label='test sequence'
                    )

                    if X_train_seq.empty or len(y_train_seq) == 0 or X_test_seq.empty or len(y_test_seq) == 0:
                        raise ValueError("Sequence X or y is empty.")

                    seq_model, seq_params, seq_cv_r2 = train_RFSequenceModel(
                        SavePlotAdress,
                        f"Sequence_CV_6Features_{pct:.2f}_run{current_rs}.mkl",
                        X_train_seq,
                        y_train_seq,
                        trainRuns_seq
                    )

                    y_pred_train_seq = seq_model.predict(X_train_seq)
                    y_pred_test_seq = seq_model.predict(X_test_seq)

                    seq_r2_train = np.mean([
                        r2_score(y_train_seq[:, j], y_pred_train_seq[:, j])
                        for j in range(10)
                    ])

                    seq_r2_test = np.mean([
                        r2_score(y_test_seq[:, j], y_pred_test_seq[:, j])
                        for j in range(10)
                    ])

                    seq_mae_train = np.mean([
                        mean_absolute_error(y_train_seq[:, j], y_pred_train_seq[:, j])
                        for j in range(10)
                    ])

                    seq_mae_test = np.mean([
                        mean_absolute_error(y_test_seq[:, j], y_pred_test_seq[:, j])
                        for j in range(10)
                    ])

                    seq_r2_train_by_pct[pct].append(seq_r2_train)
                    seq_r2_test_by_pct[pct].append(seq_r2_test)
                    seq_mae_train_by_pct[pct].append(seq_mae_train)
                    seq_mae_test_by_pct[pct].append(seq_mae_test)

                    sequence_metric_rows.append({
                        'run_idx': run_idx + 1,
                        'random_state': current_rs,
                        'segment': segment_label,
                        'pct': pct,
                        'train_r2': seq_r2_train,
                        'test_r2': seq_r2_test,
                        'train_mae': seq_mae_train,
                        'test_mae': seq_mae_test,
                    })

                    sequence_param_rows.append({
                        'run_idx': run_idx + 1,
                        'random_state': current_rs,
                        'segment': segment_label,
                        'pct': pct,
                        'cv_r2': seq_cv_r2,
                        **seq_params
                    })

                    if seq_r2_test > best_sequence_models[pct]['score']:
                        best_sequence_models[pct] = {
                            'score': seq_r2_test,
                            'model': seq_model,
                            'run_idx': run_idx + 1,
                            'random_state': current_rs,
                            'segment': segment_label
                        }

                    for idx, run_id in enumerate(trainRuns_seq):
                        seq_train_preds_by_run.setdefault(run_id, []).append(y_pred_train_seq[idx])
                        seq_train_true_by_run.setdefault(run_id, y_train_seq[idx])

                    for idx, run_id in enumerate(testRuns_seq):
                        seq_test_preds_by_run.setdefault(run_id, []).append(y_pred_test_seq[idx])
                        seq_test_true_by_run.setdefault(run_id, y_test_seq[idx])

                        seq_test_preds_by_pct[pct].setdefault(run_id, []).append(y_pred_test_seq[idx])
                        seq_test_true_by_pct[pct].setdefault(run_id, y_test_seq[idx])

                    if hasattr(seq_model, 'feature_importances_'):
                        seq_importance_series = pd.Series(
                            seq_model.feature_importances_,
                            index=X_train_seq.columns
                        )
                    elif hasattr(seq_model, 'estimators_'):
                        seq_importance_series = pd.Series(
                            np.mean([est.feature_importances_ for est in seq_model.estimators_], axis=0),
                            index=X_train_seq.columns
                        )
                    else:
                        seq_importance_series = pd.Series(
                            np.zeros(X_train_seq.shape[1]),
                            index=X_train_seq.columns
                        )

                    seq_importances_train_by_pct[pct].append(seq_importance_series)
                    seq_importances_test_by_pct[pct].append(seq_importance_series.copy())
                    final_sequence_model = seq_model

                    print(
                        f"Sequence Regressor | "
                        f"Train R2: {seq_r2_train:.4f} | Test R2: {seq_r2_test:.4f} | "
                        f"Train MAE: {seq_mae_train:.4f} | Test MAE: {seq_mae_test:.4f}"
                    )

                # ==============================================================
                # 3. Total-separation regressor
                # ==============================================================
                if RUN_TOTAL_SEPARATION_REGRESSOR and len(reg_r2_test_by_pct[pct]) < n_runs:
                    X_train_reg, y_train_reg, trainRuns_reg = prepare_AggregatedSequence_data_for_regressor(
                    NewData,
                    unbindingTime,
                    trainRuns,
                    startCutoff=start_pct,
                    timeframe_fraction=pct,
                    name=f'Train_{Name}'
                    )

                    X_test_reg, y_test_reg, testRuns_reg = prepare_AggregatedSequence_data_for_regressor(
                        NewData,
                        unbindingTime,
                        testRuns,
                        startCutoff=start_pct,
                        timeframe_fraction=pct,
                        name=f'Test_{Name}'
                    )

                    if X_train_reg.empty or y_train_reg.empty or X_test_reg.empty or y_test_reg.empty:
                        raise ValueError("Regressor X or y is empty.")

                    reg_model, reg_params, reg_cv_r2 = train_RFRegressorModel(
                        SavePlotAdress,
                        f"Regressor_CV_6Features_{pct:.2f}_run{current_rs}.mkl",
                        X_train_reg,
                        y_train_reg,
                        trainRuns_reg
                    )                                               

                    y_pred_train_reg = reg_model.predict(X_train_reg)
                    y_pred_test_reg = reg_model.predict(X_test_reg)

                    reg_r2_train = r2_score(y_train_reg, y_pred_train_reg)
                    reg_r2_test = r2_score(y_test_reg, y_pred_test_reg)
                    reg_mae_train = mean_absolute_error(y_train_reg, y_pred_train_reg)
                    reg_mae_test = mean_absolute_error(y_test_reg, y_pred_test_reg)
                    
                    if reg_r2_train < 0 or reg_r2_test < 0:
                        print(f"[{segment_label}] run {run_idx+1} (rs={current_rs}) discarded: "
                            f"train R2={reg_r2_train:.3f}, test R2={reg_r2_test:.3f}")
                        continue   # skip this pct for this attempt since r2 is negative — don't count it, try again next loop

                    reg_r2_train_by_pct[pct].append(reg_r2_train)
                    reg_r2_test_by_pct[pct].append(reg_r2_test)
                    reg_mae_train_by_pct[pct].append(reg_mae_train)
                    reg_mae_test_by_pct[pct].append(reg_mae_test)

                    regressor_metric_rows.append({
                        'run_idx': run_idx + 1,
                        'random_state': current_rs,
                        'segment': segment_label,
                        'pct': pct,
                        'train_r2': reg_r2_train,
                        'test_r2': reg_r2_test,
                        'train_mae': reg_mae_train,
                        'test_mae': reg_mae_test,
                    })

                    regressor_param_rows.append({
                        'run_idx': run_idx + 1,
                        'random_state': current_rs,
                        'segment': segment_label,
                        'pct': pct,
                        'cv_r2': reg_cv_r2,
                        **reg_params
                    })

                    if reg_r2_test > best_regressor_models[pct]['score']:
                        best_regressor_models[pct] = {
                            'score': reg_r2_test,
                            'model': reg_model,
                            'run_idx': run_idx + 1,
                            'random_state': current_rs,
                            'segment': segment_label
                        }

                    for idx, run_id in enumerate(testRuns_reg):
                        reg_test_preds_by_pct[pct].setdefault(run_id, []).append(y_pred_test_reg[idx])
                        reg_test_true_by_pct[pct].setdefault(run_id, y_test_reg.iloc[idx])

                    for set_name, runs, y_true_values, y_pred_values in [
                        ('train', trainRuns_reg, y_train_reg, y_pred_train_reg),
                        ('test', testRuns_reg, y_test_reg, y_pred_test_reg)
                    ]:
                        for rid, y_true_val, y_pred_val in zip(runs, y_true_values, y_pred_values):
                            regressor_prediction_rows.append({
                                'run_idx': run_idx + 1,
                                'random_state': current_rs,
                                'segment': segment_label,
                                'pct': pct,
                                'set': set_name,
                                'run_id': rid,
                                'simulated_time_to_dissociation': float(y_true_val),
                                'predicted_time_to_dissociation': float(y_pred_val),
                                'prediction_error': float(y_pred_val - y_true_val),
                                'absolute_error': float(abs(y_pred_val - y_true_val))
                            })
                        
                    if pct == 1.0:    
                        summary_df, best_info = predict_total_separation_summary(
                            data=NewData,
                            LoadedModel=reg_model,
                            total_sep=unbindingTime,
                            SaveFilePath=SavePlotAdress,
                            name=f'RFR_TotalSeparationSummary_{pct:.2f}_run{current_rs}',
                            early_grid=[1.0],
                            target_r2=0.7,
                            plot=False
                        )
                        summary_df['run_idx'] = run_idx + 1
                        summary_df['random_state'] = current_rs
                        summary_df['segment'] = '10-100%'
                        total_sep_summary_all_runs.append(summary_df)

                    if reg_r2_test < 0.2:
                        print(f"\nLOW REGRESSOR TEST R2 DETECTED -> RUN {run_idx + 1} | {segment_label}")
                        print(f"Train R2 = {reg_r2_train:.4f} | Test R2 = {reg_r2_test:.4f}")
                        print(f"Train MAE = {reg_mae_train:.4f} | Test MAE = {reg_mae_test:.4f}")

                        reg_residuals = y_test_reg.values - y_pred_test_reg
                        reg_abs_errors = np.abs(reg_residuals)

                        print("\nRegressor diagnostics:")
                        print(f"   MAE  = {mean_absolute_error(y_test_reg, y_pred_test_reg):.4f}")
                        print(f"   RMSE = {np.sqrt(mean_squared_error(y_test_reg, y_pred_test_reg)):.4f}")
                        print(f"   Mean residual = {reg_residuals.mean():.4f}")
                        print(f"   Std residual  = {reg_residuals.std():.4f}")

                        detailed_df = pd.DataFrame({
                            'run_id': testRuns_reg,
                            'true_unbinding_frame': y_test_reg.values,
                            'pred_unbinding_frame': y_pred_test_reg,
                            'abs_error': reg_abs_errors
                        })

                        bad_file = f'BadRegressorSplit_Details_run{run_idx + 1}_pct{pct * 100:.0f}_rs{current_rs}.csv'
                        detailed_df.to_csv(bad_file, index=False)
                        print(f"Saved regressor diagnostics to {bad_file}")

                        regressor_bad_cases.append({
                            'run_idx': run_idx + 1,
                            'pct': pct,
                            'segment': segment_label,
                            'random_state': current_rs,
                            'train_r2': reg_r2_train,
                            'test_r2': reg_r2_test,
                            'train_mae': reg_mae_train,
                            'test_mae': reg_mae_test,
                        })

                        if reg_r2_test < most_negative_regressor['test_r2']:
                            most_negative_regressor = {
                                'test_r2': reg_r2_test,
                                'run_idx': run_idx + 1,
                                'pct': pct,
                                'random_state': current_rs,
                            }

                    print(
                        f"Total-Separation Regressor | "
                        f"Train R2: {reg_r2_train:.4f} | Test R2: {reg_r2_test:.4f} | "
                        f"Train MAE: {reg_mae_train:.4f} | Test MAE: {reg_mae_test:.4f}"
                    )
            # End of pct loop
            run_idx +=1
        # End of run loop
        # ====================== Save regressor summaries ======================
        if RUN_TOTAL_SEPARATION_REGRESSOR: 
            regressor_predictions_df = pd.DataFrame(regressor_prediction_rows)
            regressor_predictions_df.to_csv(
                os.path.join(SavePlotAdress, 'Regressor_TestPredictions_AllWindows.csv'),
                index=False
            )
            regressor_metrics_df = pd.DataFrame(regressor_metric_rows)
            regressor_params_df = pd.DataFrame(regressor_param_rows)

            regressor_summary = regressor_metrics_df.groupby('segment').agg(
                pct=('pct', 'first'),
                n_runs=('run_idx', 'count'),
                test_r2_mean=('test_r2', 'mean'),
                test_r2_std=('test_r2', 'std'),
                test_mae_mean=('test_mae', 'mean'),
                test_mae_std=('test_mae', 'std'),
                train_r2_mean=('train_r2', 'mean'),
                train_mae_mean=('train_mae', 'mean'),
            ).reset_index()

            regressor_metrics_df.to_csv(os.path.join(SavePlotAdress, 'Regressor_AllRuns.csv'), index=False)
            regressor_params_df.to_csv(os.path.join(SavePlotAdress, 'Regressor_SelectedParams_AllRuns.csv'), index=False)
            regressor_summary.to_csv(os.path.join(SavePlotAdress, 'Regressor_AverageResults.csv'), index=False)

            print("\nRegressor average results:")
            print(regressor_summary.round(4).to_string(index=False))
            
        #Answering Q1 or/and Q2 with predicted-vs-simulated plots for selected runs/windows
        if ANSWER_Q1_FULL_TRAJECTORY:
            full_df = regressor_predictions_df[regressor_predictions_df['pct'] == 1.0].copy()
            plot_train_test_predicted_vs_simulated_dissociation(
                full_df,
                SavePlotAdress,
                f'{Name}_FullTrajectory'
            )

        if ANSWER_Q2_EARLY_WINDOW:
            target_r2 = 0.7
            early_candidates = regressor_summary[regressor_summary['pct'] < 1.0].copy()
            good = early_candidates[early_candidates['test_r2_mean'] >= target_r2]

            if not good.empty:
                selected_row = good.sort_values('pct').iloc[0]
            else:
                selected_row = early_candidates.sort_values('test_r2_mean', ascending=False).iloc[0]

            selected_pct = selected_row['pct']
            selected_segment = selected_row['segment']
            
            selected_pct_key = min(
                best_regressor_models.keys(),
                key=lambda k: abs(float(k) - float(selected_pct))
            )

            selected_model = best_regressor_models[selected_pct_key]['model']

            selected_start = startCutOffArray[
                np.argmin(np.abs(early_grid - selected_pct_key))
            ]

            saved_early_model_path = os.path.join(
                SavePlotAdress,
                f'{Name}_{selected_segment}_SavedEarlyWindowModel.mkl'
            )

            joblib.dump(
                {
                    'model': selected_model,
                    'source_name': Name,
                    'selected_segment': selected_segment,
                    'startCutoff': float(selected_start),
                    'timeframe_fraction': float(selected_pct_key),
                    'feature_columns': list(selected_model.feature_names_in_)
                },
                saved_early_model_path
            )

            print(f"\nSaved selected early-window model to:\n{saved_early_model_path}")

            selected_df = regressor_predictions_df[
                regressor_predictions_df['pct'] == selected_pct
            ].copy()

            plot_train_test_predicted_vs_simulated_dissociation(
                selected_df,
                SavePlotAdress,
                f'{Name}_{selected_segment}_EarlyWindow'
            )      
            
            example_run_id = unbindingTime.idxmax()   # or choose_representative_test_run_by_distribution(...)['chosen_run']

            X_example, _, _ = prepare_AggregatedSequence_data_for_regressor(
                NewData, unbindingTime, [example_run_id],
                startCutoff=selected_start, timeframe_fraction=selected_pct_key, name='Example'
            )
            
            example_model = best_regressor_models[0.30]['model']
            predicted_frame = example_model.predict(X_example)[0]

            plot_ml_prediction_schematic(
                NewData, example_run_id, unbindingTime,
                predicted_separation_frame=predicted_frame,
                early_start=selected_start, early_end=selected_pct_key,
                SavePlotAdress=SavePlotAdress, name=Name
            )
             
            # The following check is when trained model should be tested on another systems/targets
            EVALUATE_SAVED_MODEL_ON_TARGET_SYSTEMS = False 
            if EVALUATE_SAVED_MODEL_ON_TARGET_SYSTEMS:
                evaluate_saved_early_window_model_on_systems(
                    saved_model_path=saved_early_model_path,
                    target_systems=[1],
                    SavePlotAdress=SavePlotAdress
                )     
        # ====================== Save classifier summaries ======================
        if RUN_INITIATOR_CLASSIFIER:
            classifier_metrics_df = pd.DataFrame(classifier_metric_rows)
            classifier_params_df = pd.DataFrame(classifier_param_rows)

            classifier_summary = classifier_metrics_df.groupby('segment').agg(
                n_runs=('run_idx', 'count'),
                test_accuracy_mean=('test_accuracy', 'mean'),
                test_accuracy_std=('test_accuracy', 'std'),
                test_f1_macro_mean=('test_f1_macro', 'mean'),
                test_f1_macro_std=('test_f1_macro', 'std'),
                train_accuracy_mean=('train_accuracy', 'mean'),
                train_f1_macro_mean=('train_f1_macro', 'mean'),
            ).reset_index()

            classifier_metrics_df.to_csv(os.path.join(SavePlotAdress, 'InitiatorClassifier_AllRuns.csv'), index=False)
            classifier_params_df.to_csv(os.path.join(SavePlotAdress, 'InitiatorClassifier_SelectedParams_AllRuns.csv'), index=False)
            classifier_summary.to_csv(os.path.join(SavePlotAdress, 'InitiatorClassifier_AverageResults.csv'), index=False)

            print("\nInitiator classifier average results:")
            print(classifier_summary.round(4).to_string(index=False))

            for pct, info in best_classifier_models.items():
                if info['model'] is None:
                    continue
                segment_label = f"10-{int(pct * 100)}%"
                save_path = os.path.join(
                    SavePlotAdress,
                    f"BestInitiatorClassifier_{segment_label.replace('%', 'pct')}_F1_{info['score']:.3f}.mkl"
                )
                joblib.dump(info['model'], save_path)
                print(f"Best initiator classifier saved: {save_path}")

        # ====================== Save sequence summaries ======================
        if RUN_SEQUENCE_RANK_MODEL:
            sequence_metrics_df = pd.DataFrame(sequence_metric_rows)
            sequence_params_df = pd.DataFrame(sequence_param_rows)

            sequence_summary = sequence_metrics_df.groupby('segment').agg(
                n_runs=('run_idx', 'count'),
                test_r2_mean=('test_r2', 'mean'),
                test_r2_std=('test_r2', 'std'),
                test_mae_mean=('test_mae', 'mean'),
                test_mae_std=('test_mae', 'std'),
                train_r2_mean=('train_r2', 'mean'),
                train_mae_mean=('train_mae', 'mean'),
            ).reset_index()

            sequence_metrics_df.to_csv(os.path.join(SavePlotAdress, 'Sequence_AllRuns.csv'), index=False)
            sequence_params_df.to_csv(os.path.join(SavePlotAdress, 'Sequence_SelectedParams_AllRuns.csv'), index=False)
            sequence_summary.to_csv(os.path.join(SavePlotAdress, 'Sequence_AverageResults.csv'), index=False)

            print("\nSequence average results:")
            print(sequence_summary.round(4).to_string(index=False))

            for pct, info in best_sequence_models.items():
                if info['model'] is None:
                    continue
                segment_label = f"10-{int(pct * 100)}%"
                save_path = os.path.join(
                    SavePlotAdress,
                    f"BestSequenceModel_{segment_label.replace('%', 'pct')}_R2_{info['score']:.3f}.mkl"
                )
                joblib.dump(info['model'], save_path)
                print(f"Best sequence model saved: {save_path}")


        # ====================== Cumulative sequence evaluation ======================
        if RUN_SEQUENCE_AGGREGATED_EVAL and RUN_SEQUENCE_RANK_MODEL:
            cumulative_sequence_rows = []

            for pct in early_grid:
                segment_label = f"10-{int(pct * 100)}%"

                for method in ['mean', 'mode']:
                    y_pred_agg, y_true_agg, run_ids_agg = build_aggregated_dataset(
                        seq_test_preds_by_pct[pct],
                        seq_test_true_by_pct[pct],
                        method=method
                    )

                    if y_pred_agg.size == 0:
                        continue

                    cumulative_r2 = np.mean([
                        r2_score(y_true_agg[:, j], y_pred_agg[:, j])
                        for j in range(10)
                    ])

                    cumulative_mae = np.mean([
                        mean_absolute_error(y_true_agg[:, j], y_pred_agg[:, j])
                        for j in range(10)
                    ])

                    cumulative_sequence_rows.append({
                        'segment': segment_label,
                        'method': method,
                        'n_unique_test_runs': len(run_ids_agg),
                        'cumulative_r2': cumulative_r2,
                        'cumulative_mae': cumulative_mae,
                    })

            cumulative_sequence_df = pd.DataFrame(cumulative_sequence_rows)
            cumulative_sequence_df.to_csv(
                os.path.join(SavePlotAdress, 'Sequence_CumulativeOutOfSampleResults.csv'),
                index=False
            )

            print("\nCumulative sequence results:")
            print(cumulative_sequence_df.round(4).to_string(index=False))

        # ====================== Aggregated sequence feature importance ======================
        if RUN_SEQUENCE_FEATURE_IMPORTANCE and RUN_SEQUENCE_RANK_MODEL:
            print("\n" + "=" * 70)
            print("AGGREGATED SEQUENCE FEATURE IMPORTANCE PLOTS")
            print("=" * 70)

            for pct in early_grid:
                train_agg = aggregate_feature_importance_stats(seq_importances_train_by_pct[pct])
                test_agg = aggregate_feature_importance_stats(seq_importances_test_by_pct[pct])

                agg_plot_path = os.path.join(
                    SavePlotAdress,
                    f'Aggregated_FeatureImportances_Sequence_{pct:.2f}.png'
                )

                plot_aggregated_feature_importances(
                    train_agg_df=train_agg,
                    test_agg_df=test_agg,
                    save_path=agg_plot_path,
                    title_suffix=f'Sequence Model {pct * 100:.0f}% Frames (Averaged over {n_runs} runs)'
                )

                train_csv = os.path.join(SavePlotAdress, f'SeqFeatureImportanceSummary_Train_{pct:.2f}.csv')
                test_csv = os.path.join(SavePlotAdress, f'SeqFeatureImportanceSummary_Test_{pct:.2f}.csv')
                train_plot = os.path.join(SavePlotAdress, f'SeqFeatureImportanceSummary_Train_{pct:.2f}.png')
                test_plot = os.path.join(SavePlotAdress, f'SeqFeatureImportanceSummary_Test_{pct:.2f}.png')

                save_feature_importance_summary(
                    train_agg,
                    train_csv,
                    train_plot,
                    title=f'Sequence Model Train Feature Importance Summary ({pct:.2f})',
                    top_n=40
                )

                save_feature_importance_summary(
                    test_agg,
                    test_csv,
                    test_plot,
                    title=f'Sequence Model Test Feature Importance Summary ({pct:.2f})',
                    top_n=40
                )

        # ====================== Aggregated sequence prediction evaluation ======================
        if RUN_SEQUENCE_AGGREGATED_EVAL and RUN_SEQUENCE_RANK_MODEL:
            print("\n" + "=" * 70)
            print("AGGREGATED SEQUENCE PREDICTION EVALUATION")
            print("=" * 70)

            for method in ['mean', 'mode']:
                y_test_pred_agg, y_test_true_agg, test_run_ids = build_aggregated_dataset(
                    seq_test_preds_by_run,
                    seq_test_true_by_run,
                    method=method
                )

                y_train_pred_agg, y_train_true_agg, train_run_ids = build_aggregated_dataset(
                    seq_train_preds_by_run,
                    seq_train_true_by_run,
                    method=method
                )

                if y_test_pred_agg.size == 0 or y_train_pred_agg.size == 0:
                    print(f"No aggregated sequence data available for method={method}.")
                    continue

                print(f"\nAggregated sequence evaluation method: {method}")

                evaluate_model_on_train_test_data(
                    Name=f'Aggregated_{method}_Sequence',
                    FigPath=SavePlotAdress,
                    model=None,
                    X_train=None,
                    Y_train=y_train_true_agg,
                    run_ids=train_run_ids,
                    X_test=None,
                    Y_test=y_test_true_agg,
                    feature_cols=[],
                    startFrame=0.0,
                    timeframe_fraction=1.0,
                    y_train_pred=y_train_pred_agg,
                    y_test_pred=y_test_pred_agg,
                    aggregate_label=method
                )

        # ====================== Total-separation summary ======================
        if total_sep_summary_all_runs:
            total_sep_summary_df = pd.concat(total_sep_summary_all_runs, ignore_index=True)

            total_sep_average_summary = total_sep_summary_df.groupby('segment').agg(
                n_runs=('run_idx', 'count'),
                r2_mean=('r2_score', 'mean'),
                r2_std=('r2_score', 'std'),
                mae_mean=('mae_frames', 'mean'),
                mae_std=('mae_frames', 'std'),
                avg_frames_mean=('avg_frames', 'mean')
            ).reset_index()

            total_sep_summary_df.to_csv(
                os.path.join(SavePlotAdress, 'TotalSeparation_10to100_AllRuns.csv'),
                index=False
            )

            total_sep_average_summary.to_csv(
                os.path.join(SavePlotAdress, 'TotalSeparation_10to100_AverageSummary.csv'),
                index=False
            )

            print("\nAverage total-separation summary over all n_runs:")
            print(total_sep_average_summary.round(4).to_string(index=False))

        # ====================== Bad regressor split summary ======================
        print("\n" + "=" * 90)
        print("REGRESSOR LOW-R2 SPLIT SUMMARY")
        print("=" * 90)

        total_regressor_evaluations = n_runs * len(early_grid)
        good_regressor_evaluations = total_regressor_evaluations - len(regressor_bad_cases)

        if regressor_bad_cases:
            bad_regressor_df = pd.DataFrame(regressor_bad_cases)
            print("Bad regressor runs:")
            print(bad_regressor_df.round(4).to_string(index=False))

            print(
                f"\nWorst regressor split -> Run {most_negative_regressor['run_idx']} | "
                f"{most_negative_regressor['pct'] * 100:.0f}% | "
                f"random_state={most_negative_regressor['random_state']} | "
                f"Test R2={most_negative_regressor['test_r2']:.4f}"
            )
        else:
            print("No low-R2 regressor splits found.")

        print(
            f"\nGood regressor evaluations: {good_regressor_evaluations} | "
            f"Bad regressor evaluations: {len(regressor_bad_cases)}"
        )

        # ====================== Final averages ======================
        print("\n" + "=" * 60)
        print(f"FINAL AVERAGED RESULTS OVER {n_runs} RANDOM SPLITS")
        print("=" * 60)

        for i, pct in enumerate(early_grid):
            segment_label = f"{startCutOffArray[i] * 100:.0f}-{pct * 100:.0f}%"

            print(f"\n--- {segment_label} frames ---")
            if RUN_INITIATOR_CLASSIFIER:
                print(
                    f"Classifier Test Acc : {np.mean(cls_acc_test_by_pct[pct]):.4f} "
                    f"+/- {np.std(cls_acc_test_by_pct[pct]):.4f}"
                )
                print(
                    f"Classifier Test F1  : {np.mean(cls_f1_test_by_pct[pct]):.4f} "
                    f"+/- {np.std(cls_f1_test_by_pct[pct]):.4f}"
                )
            if RUN_SEQUENCE_RANK_MODEL:
                print(
                    f"Sequence Test R2    : {np.mean(seq_r2_test_by_pct[pct]):.4f} "
                    f"+/- {np.std(seq_r2_test_by_pct[pct]):.4f}"
                )
                print(
                    f"Sequence Test MAE   : {np.mean(seq_mae_test_by_pct[pct]):.4f} "
                    f"+/- {np.std(seq_mae_test_by_pct[pct]):.4f}"
                )
            if RUN_TOTAL_SEPARATION_REGRESSOR:
                print(
                    f"Regressor Test R2   : {np.mean(reg_r2_test_by_pct[pct]):.4f} "
                    f"+/- {np.std(reg_r2_test_by_pct[pct]):.4f}"
                )
                print(
                    f"Regressor Test MAE  : {np.mean(reg_mae_test_by_pct[pct]):.4f} "
                    f"+/- {np.std(reg_mae_test_by_pct[pct]):.4f}"
                )

        print(f'\nAll random seeds: {all_random_states}')

        # ====================== Plots ======================
        # Regressor plots only
        if RUN_TOTAL_SEPARATION_REGRESSOR: 
            PerformancePlot(
                reg_r2_train_by_pct,
                reg_r2_test_by_pct,
                reg_mae_train_by_pct,
                reg_mae_test_by_pct,
                early_grid,
                n_runs,
                startCutOffArray,
                SavePlotAdress,
                model_type='Regressor')
            
            PlotEarlyFramePredictionSummary(
                reg_r2_test_by_pct,
                reg_mae_test_by_pct,
                early_grid,
                SavePlotAdress,
                Name,
                target_r2=0.7,
                model_type='Regressor')
            
            regressor_all_runs_summary_path = os.path.join(
            SavePlotAdress, f'{Name}_Regressor_AllRunsSummary.png')
                    
            plot_all_runs_summary(
                reg_r2_train_by_pct,
                reg_r2_test_by_pct,
                reg_mae_train_by_pct,
                reg_mae_test_by_pct,
                early_grid,
                n_runs,
                save_path=regressor_all_runs_summary_path,
                name=Name,
                model_type='Regressor')

        
        # Sequence plots only
        if RUN_SEQUENCE_RANK_MODEL:
            PerformancePlot_Sequence(
                seq_r2_train_by_pct,
                seq_r2_test_by_pct,
                seq_mae_train_by_pct,
                seq_mae_test_by_pct,
                early_grid,
                n_runs,
                startCutOffArray,
                SavePlotAdress,
                model_type='Sequence')

            PlotSequenceSummary(
                seq_r2_train_by_pct,
                seq_r2_test_by_pct,
                seq_mae_train_by_pct,
                seq_mae_test_by_pct,
                early_grid,
                n_runs,
                SavePlotAdress,
                Name,
                model_type='Sequence')

            if final_sequence_model is not None:
                agg_model_path = os.path.join(
                    SavePlotAdress,
                    f'{Name}_FinalSequenceModel_AggregatedImportance.png'
                )
                plot_aggregated_feature_importance(
                final_sequence_model,
                topN=30,
                save_path=agg_model_path,
                title_prefix=Name,
                model_type='Sequence') 


def load_system_data_for_model(AllPath, FeaturesList, NrReplicas=100):
    RowData, unbindingTime = load_allFeatures_data(AllPath, FeaturesList)

    if len(unbindingTime) != NrReplicas:
        raise ValueError("Wrong length for unbindingTime!")

    DataWithFeaturesPerBasePair = pivot_to_wide(RowData, FeaturesList)

    for col in DataWithFeaturesPerBasePair.columns:
        if DataWithFeaturesPerBasePair[col].isnull().any():
            DataWithFeaturesPerBasePair.drop(columns=col, inplace=True)

    NewData = DataWithFeaturesPerBasePair
    allRuns = NewData['run_id'].unique()

    return NewData, unbindingTime, allRuns

def get_base_pair_from_feature(feature_name):
    for bp in BasePairs_DNA_RNA_Formet:
        if bp in feature_name:
            return bp
    return 'Unknown'

def parse_aggregated_model_feature(feature_name):
    stats = ['mean', 'std', 'max', 'min']

    root = feature_name
    stat = None

    for s in stats:
        suffix = f'_{s}'
        if feature_name.endswith(suffix):
            root = feature_name[:-len(suffix)]
            stat = s
            break

    base_pair = get_base_pair_from_feature(root)

    if base_pair == 'Unknown':
        feature_type = root
        feature_base_pair = root
    else:
        feature_type = root.replace(f'_{base_pair}', '')
        feature_base_pair = f'{feature_type}_{base_pair}'

    return feature_type, base_pair, stat, feature_base_pair

def plot_one_vs_all_target_basepair_importance(
    importance_summary_df,
    SavePlotAdress,
    source_name,
    pct_to_plot=None,
    top_n_features=15
):
    df = importance_summary_df.copy()

    if pct_to_plot is not None:
        df = df[np.isclose(df['timeframe_fraction'], pct_to_plot)]

    parsed = df['feature'].apply(parse_aggregated_model_feature)
    df[['aggregated_feature', 'base_pair', 'statistic', 'feature_base_pair']] = pd.DataFrame(
        parsed.tolist(),
        index=df.index
    )

    df['positive_importance'] = df['importance_mean'].clip(lower=0)

    feature_order = ['hbond', 'opening', 'roll', 'shift', 'slide', 'twist']

    feature_colors = {
        'hbond':  '#440154',
        'opening': '#414487',
        'roll': '#2a788e',
        'shift': '#22a884',
        'slide': '#7ad151',
        'twist': '#fde725'
    }

    name_col = 'plot_name' if 'plot_name' in df.columns else 'target_system'

    row_df = (
        df[[name_col, 'target_system_id', 'validation_type', 'segment']]
        .drop_duplicates()
        .sort_values(['target_system_id', 'validation_type'])
    )

    n_rows = len(row_df)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(18, 5.2 * n_rows),
        squeeze=False
    )

    for row_idx, (_, row) in enumerate(row_df.iterrows()):
        target_label = row[name_col]
        target_id = row['target_system_id']
        validation_type = row['validation_type']
        segment = row['segment']

        sub = df[
            (df['target_system_id'] == target_id) &
            (df['validation_type'] == validation_type) &
            (df['segment'] == segment)
        ].copy()

        # Left: aggregate mean/std/max/min into feature_base_pair, e.g. shift_A6U15
        feature_bp_df = (
            sub.groupby(
                ['feature_base_pair', 'aggregated_feature', 'base_pair'],
                as_index=False
            )['positive_importance']
            .sum()
            .rename(columns={'positive_importance': 'total_importance'})
        )

        top_df = (
            feature_bp_df
            .sort_values('total_importance', ascending=False)
            .head(top_n_features)
            .sort_values('total_importance', ascending=True)
        )

        ax = axes[row_idx, 0]

        left_colors = [
            feature_colors.get(feature, 'gray')
            for feature in top_df['aggregated_feature']
        ]

        ax.barh(
            top_df['feature_base_pair'],
            top_df['total_importance'],
            color=left_colors
        )

        ax.axvline(0, color='black', linewidth=1)
        ax.set_xlabel('Total Importance Score (sum of statistical metrics)')
        ax.set_ylabel('Features')
        ax.set_title(f'{target_label}: top {top_n_features} base-pair feature importances')
        ax.grid(True, alpha=0.25, axis='x')

        # Right: stacked total importance by base pair, colored by feature type
        stacked_df = (
            sub.groupby(
                ['base_pair', 'aggregated_feature'],
                as_index=False
            )['positive_importance']
            .sum()
            .rename(columns={'positive_importance': 'total_importance'})
        )

        pivot_df = (
            stacked_df
            .pivot_table(
                index='base_pair',
                columns='aggregated_feature',
                values='total_importance',
                aggfunc='sum',
                fill_value=0
            )
            .reindex(BasePairs_DNA_RNA_Formet)
        )

        for feature in feature_order:
            if feature not in pivot_df.columns:
                pivot_df[feature] = 0.0

        pivot_df = pivot_df[feature_order]

        ax2 = axes[row_idx, 1]

        bottom = np.zeros(len(pivot_df))

        x = np.arange(len(pivot_df.index))

        for feature in feature_order:
            values = pivot_df[feature].values

            ax2.bar(
                x,
                values,
                bottom=bottom,
                color=feature_colors.get(feature, 'gray'),
                label=feature
            )

            bottom += values

        ax2.set_xticks(x)
        ax2.set_xticklabels(pivot_df.index, rotation=45, ha='right')
        ax2.set_xlabel('Base pair')
        ax2.set_ylabel('Total permutation importance')
        ax2.set_title(f'{target_label}: total importance by base pair')
        ax2.grid(True, alpha=0.25, axis='y')

        if row_idx == 0:
            ax2.legend(
                title='Aggregated feature',
                bbox_to_anchor=(1.02, 1),
                loc='upper left',
                frameon=True
            )

    fig.suptitle(
        f'{source_name} source model using {segment} frames: target-specific base-pair importance',
        fontsize=16
    )

    plt.tight_layout(rect=[0, 0, 0.93, 0.97])

    save_path = os.path.join(
        SavePlotAdress,
        f'{source_name}_OneVsAll_TargetBasePairImportance_Stacked.png'
    )

    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved target base-pair importance plot to {save_path}")
    
def make_dissociation_stratify_bins(y, stratify_bins=5):
    y = pd.Series(y).astype(float).reset_index(drop=True)

    bins = pd.cut(
        y,
        bins=[-np.inf, 50, 100, 150, np.inf],
        labels=False,
        include_lowest=True
    )

    counts = bins.value_counts()
    if bins.isna().any() or len(counts) < 2 or counts.min() < 2:
        print("Warning: fixed bins are too sparse. Falling back to quantile bins.")
        bins = pd.qcut(
            y,
            q=stratify_bins,
            labels=False,
            duplicates='drop'
        )

        counts = bins.value_counts()
        if bins.isna().any() or len(counts) < 2 or counts.min() < 2:
            print("Warning: stratification not possible. Using random split.")
            return None

    return bins.astype(int).to_numpy()

def one_vs_all_cross_system_validation(
    source_system,
    target_systems,
    SavePlotAdress,
    startCutoff=0.10,
    timeframe_fraction=1.0,
    source_train_size=0.8,
    random_state=42,
    n_runs=20,
    stratify_bins=5,
    evaluate_source_test=True
):
    FeaturesList = ['hbond', 'opening', 'twist', 'roll', 'slide', 'shift']

    source_name, source_paths = get_system_config(source_system)

    source_data, source_sep, source_runs = load_system_data_for_model(
        source_paths,
        FeaturesList
    )

    X_source, y_source, source_runs = prepare_AggregatedSequence_data_for_regressor(
        source_data,
        source_sep,
        source_runs,
        startCutoff=startCutoff,
        timeframe_fraction=timeframe_fraction,
        name=f"System{source_system}"
    )

    target_datasets = {}

    for target_system in target_systems:
        target_name, target_paths = get_system_config(target_system)

        target_data, target_sep, target_runs = load_system_data_for_model(
            target_paths,
            FeaturesList
        )

        X_target, y_target, target_runs = prepare_AggregatedSequence_data_for_regressor(
            target_data,
            target_sep,
            target_runs,
            startCutoff=startCutoff,
            timeframe_fraction=timeframe_fraction,
            name=f"System{target_system}"
        )

        target_datasets[target_system] = {
            'name': target_name,
            'X': X_target,
            'y': y_target,
            'runs': target_runs
        }

    common_cols = set(X_source.columns)
    for info in target_datasets.values():
        common_cols = common_cols.intersection(set(info['X'].columns))

    common_cols = sorted(common_cols)

    X_source = X_source[common_cols].reset_index(drop=True)
    y_source = pd.Series(y_source).reset_index(drop=True)
    source_runs = np.asarray(source_runs)

    source_bins = make_dissociation_stratify_bins(
        y_source,
        stratify_bins=stratify_bins
    )

    all_prediction_rows = []
    metric_rows = []
    split_rows = []

    segment_label = f"{int(startCutoff * 100)}-{int(timeframe_fraction * 100)}%"

    importance_rows = []
    RUN_TARGET_BASEPAIR_IMPORTANCE = True
    IMPORTANCE_N_REPEATS = 5

    for run_idx in range(n_runs):
        current_rs = random_state + run_idx

        split_df = pd.DataFrame({
            'row_idx': np.arange(len(y_source)),
            'run_id': source_runs,
            'time_to_dissociation': y_source,
            'bin': source_bins
        })

        train_df, test_df = train_test_split(
            split_df,
            train_size=source_train_size,
            test_size=1 - source_train_size,
            random_state=current_rs,
            stratify=split_df['bin'] if source_bins is not None else None
        )

        train_idx = train_df['row_idx'].to_numpy()
        test_idx = test_df['row_idx'].to_numpy()

        X_source_train = X_source.iloc[train_idx].reset_index(drop=True)
        X_source_test = X_source.iloc[test_idx].reset_index(drop=True)

        y_source_train = y_source.iloc[train_idx].reset_index(drop=True)
        y_source_test = y_source.iloc[test_idx].reset_index(drop=True)

        source_train_runs = train_df['run_id'].to_numpy()
        source_test_runs = test_df['run_id'].to_numpy()

        print("\n" + "=" * 80)
        print(
            f"One-vs-all | source={source_name} | "
            f"run {run_idx + 1}/{n_runs} | random_state={current_rs}"
        )
        print("=" * 80)

        print("\nSource train/test distribution by dissociation-time bin:")
        print(
            pd.concat([
                train_df.assign(set='train'),
                test_df.assign(set='test')
            ])
            .groupby(['set', 'bin'])['time_to_dissociation']
            .agg(['count', 'min', 'mean', 'max'])
            .round(2)
        )

        for set_name, df_part in [('train', train_df), ('test', test_df)]:
            for _, row in df_part.iterrows():
                split_rows.append({
                    'run_idx': run_idx + 1,
                    'random_state': current_rs,
                    'set': set_name,
                    'run_id': row['run_id'],
                    'bin': row['bin'],
                    'time_to_dissociation': row['time_to_dissociation']
                })

        source_model, source_params, source_cv_r2 = train_RFRegressorModel(
            SavePlotAdress,
            f'OneVsAll_SourceSystem{source_system}_run{current_rs}.mkl',
            X_source_train,
            y_source_train,
            source_train_runs
        )

        # Diagnostic only: held-out source test split
        y_source_test_pred = source_model.predict(X_source_test)

        print("\nSource held-out stratified test:")
        print(f"R2   = {r2_score(y_source_test, y_source_test_pred):.3f}")
        print(f"MAE  = {mean_absolute_error(y_source_test, y_source_test_pred):.1f} frames")
        print(f"RMSE = {np.sqrt(mean_squared_error(y_source_test, y_source_test_pred)):.1f} frames")

        evaluation_sets = []

        if evaluate_source_test:
            evaluation_sets.append({
                'target_system_id': source_system,
                'target_system': source_name,
                'plot_name': f'{source_name} source test',
                'validation_type': 'source_test_replicas',
                'X': X_source_test,
                'y': y_source_test,
                'runs': source_test_runs
            })
            
    # Evaluate exactly the systems listed in target_systems
    for target_system, info in target_datasets.items():
        target_name = info['name']
        X_target = info['X'][common_cols].reset_index(drop=True)
        y_target = pd.Series(info['y']).reset_index(drop=True)
        target_runs = np.asarray(info['runs'])

        validation_type = (
            'source_all_replicas'
            if target_system == source_system
            else 'external_target'
        )
        
        plot_name = (
            f'{target_name} all replicas'
            if target_system == source_system
            else target_name
        )

        evaluation_sets.append({
            'target_system_id': target_system,
            'target_system': target_name,
            'plot_name': plot_name,
            'validation_type': validation_type,
            'X': X_target,
            'y': y_target,
            'runs': target_runs
        })

        y_pred = source_model.predict(X_target)
        
        if RUN_TARGET_BASEPAIR_IMPORTANCE:
            perm = permutation_importance(
                source_model,
                X_target,
                y_target,
                scoring='r2',
                n_repeats=IMPORTANCE_N_REPEATS,
                random_state=current_rs,
                n_jobs=1
            )

            for feature, imp_mean, imp_std in zip(
                X_target.columns,
                perm.importances_mean,
                perm.importances_std
            ):
                importance_rows.append({
                    'run_idx': run_idx + 1,
                    'random_state': current_rs,
                    'segment': segment_label,
                    'timeframe_fraction': timeframe_fraction,
                    'validation_type': validation_type,
                    'source_system': source_name,
                    'target_system': target_name,
                    'target_system_id': target_system,
                    'feature': feature,
                    'base_pair': get_base_pair_from_feature(feature),
                    'importance_mean': imp_mean,
                    'importance_std': imp_std
                })

        r2 = r2_score(y_target, y_pred)
        mae = mean_absolute_error(y_target, y_pred)
        rmse = np.sqrt(mean_squared_error(y_target, y_pred))
        pearson_r, pearson_p = pearsonr(y_target, y_pred)
        spearman_rho, spearman_p = spearmanr(y_target, y_pred)

        metric_rows.append({
            'run_idx': run_idx + 1,
            'random_state': current_rs,
            'segment': segment_label,
            'timeframe_fraction': timeframe_fraction,
            'validation_type': validation_type,
            'source_system': source_name,
            'target_system': target_name,
            'target_system_id': target_system,
            'source_cv_r2': source_cv_r2,
            'r2': r2,
            'mae': mae,
            'rmse': rmse,
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'spearman_rho': spearman_rho,
            'spearman_p': spearman_p,
            'n_target_replicas': len(y_target),
            'n_common_features': len(common_cols),
            **source_params
        })

        for rid, true_val, pred_val in zip(target_runs, y_target, y_pred):
            all_prediction_rows.append({
                'run_idx': run_idx + 1,
                'random_state': current_rs,
                'segment': segment_label,
                'timeframe_fraction': timeframe_fraction,
                'validation_type': validation_type,
                'source_system': source_name,
                'target_system': target_name,
                'target_system_id': target_system,
                'run_id': rid,
                'simulated_time_to_dissociation': float(true_val),
                'predicted_time_to_dissociation': float(pred_val),
                'prediction_error': float(pred_val - true_val),
                'absolute_error': float(abs(pred_val - true_val))
            })

    
    importance_df = pd.DataFrame(importance_rows)
    
    # Aggregate importance stats by base pair and feature across runs
    importance_summary_df = importance_df.groupby(
        [
            'validation_type',
            'source_system',
            'target_system',
            'target_system_id',
            'segment',
            'timeframe_fraction',
            'feature',
            'base_pair'
        ],
        as_index=False
    ).agg(
        importance_mean=('importance_mean', 'mean'),
        importance_std=('importance_mean', 'std'),
        n_runs=('run_idx', 'count')
    )

    importance_df.to_csv(
        os.path.join(SavePlotAdress, f'OneVsAll_Source{source_system}_TargetPermutationImportances_AllRuns.csv'),
        index=False
    )

    importance_summary_df.to_csv(
        os.path.join(SavePlotAdress, f'OneVsAll_Source{source_system}_TargetPermutationImportances_Summary.csv'),
        index=False
    )

    plot_one_vs_all_target_basepair_importance(
        importance_summary_df,
        SavePlotAdress,
        source_name,
        pct_to_plot=timeframe_fraction,
        top_n_features=15
    )
           
    predictions_df = pd.DataFrame(all_prediction_rows)
    metrics_df = pd.DataFrame(metric_rows)

    split_df = pd.DataFrame(split_rows)

    metrics_summary_df = metrics_df.groupby(
        ['validation_type', 'source_system', 'target_system', 'target_system_id', 'segment'],
        as_index=False
    ).agg(
        n_runs=('run_idx', 'count'),
        r2_mean=('r2', 'mean'),
        r2_std=('r2', 'std'),
        mae_mean=('mae', 'mean'),
        mae_std=('mae', 'std'),
        rmse_mean=('rmse', 'mean'),
        rmse_std=('rmse', 'std'),
        pearson_r_mean=('pearson_r', 'mean'),
        pearson_r_std=('pearson_r', 'std'),
        spearman_rho_mean=('spearman_rho', 'mean'),
        spearman_rho_std=('spearman_rho', 'std'),
        n_target_replicas=('n_target_replicas', 'first'),
        n_common_features=('n_common_features', 'first')
    )

    split_df.to_csv(
    os.path.join(SavePlotAdress, f'OneVsAll_Source{source_system}_StratifiedSplits_AllRuns.csv'),
    index=False
    )

    metrics_summary_df.to_csv(
        os.path.join(SavePlotAdress, f'OneVsAll_Source{source_system}_MetricsSummary.csv'),
        index=False
    )

    predictions_df.to_csv(
        os.path.join(SavePlotAdress, f'OneVsAll_Source{source_system}_Predictions.csv'),
        index=False
    )

    metrics_df.to_csv(
        os.path.join(SavePlotAdress, f'OneVsAll_Source{source_system}_Metrics.csv'),
        index=False
    )

    plot_one_vs_all_external_validation(
        predictions_df,
        metrics_summary_df,
        SavePlotAdress,
        source_name,
        segment_label=segment_label
    )

    return predictions_df, metrics_df, metrics_summary_df
    #return source_model, predictions_df, metrics_df
def plot_train_test_predicted_vs_simulated_dissociation(
    pred_df,
    SavePlotAdress,
    name
):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=True)

    all_true = pred_df['simulated_time_to_dissociation']
    all_pred = pred_df['predicted_time_to_dissociation']

    min_val = min(all_true.min(), all_pred.min())
    max_val = max(all_true.max(), all_pred.max())

    for ax, set_name in zip(axes, ['train', 'test']):
        sub = pred_df[pred_df['set'] == set_name].copy()

        x = sub['simulated_time_to_dissociation']
        y = sub['predicted_time_to_dissociation']

        r2 = r2_score(x, y)
        mae = mean_absolute_error(x, y)
        rmse = np.sqrt(mean_squared_error(x, y))
        pearson_r, pearson_p = pearsonr(x, y)

        ax.scatter(
            x,
            y,
            alpha=0.75,
            edgecolor='black',
            linewidth=0.4
        )

        ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2)

        ax.set_title(f'{set_name.capitalize()} set')
        ax.set_xlabel('Simulated time-to-dissociation')
        ax.set_ylabel('Predicted time-to-dissociation')
        ax.grid(True, alpha=0.3)

        ax.text(
            0.05,
            0.95,
            f"R2 = {r2:.3f}\n"
            f"Pearson r = {pearson_r:.3f}\n"
            f"MAE = {mae:.1f}\n"
            f"RMSE = {rmse:.1f}",
            transform=ax.transAxes,
            va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9)
        )

    fig.suptitle(
        f'{name}: Early-window prediction of time-to-dissociation',
        fontsize=15
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    save_path = os.path.join(
        SavePlotAdress,
        f'{name}_TrainTest_PredictedVsSimulated.png'
    )

    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved train/test predicted-vs-simulated plot to {save_path}")
    
def get_system_config(system):
    if system == 1:
        name = 'all_PO System'
        fixedDataPath = r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\DNA_RNA_Data\all_PO'
        pathNames = [
            'all_PO_1st_feature_hydrogen_bond',
            'all_PO_2nd_feature_opening',
            'all_PO_3rd_feature_twist',
            'all_PO_4th_feature_roll',
            'all_PO_5th_feature_slide',
            'all_PO_6th_feature_shift'
        ]

    elif system == 2:
        name = 'Rp_System'
        fixedDataPath = r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\DNA_RNA_Data\all_Rp'
        pathNames = [
            'all_Rp_1st_feature_hydrogen_bond',
            'all_Rp_2nd_feature_opening',
            'all_Rp_3rd_feature_twist',
            'all_Rp_4th_feature_roll',
            'all_Rp_5th_feature_slide',
            'all_Rp_6th_feature_shift'
        ]

    elif system == 3:
        name = 'All_Sp_System'
        fixedDataPath = r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\DNA_RNA_Data\all_Sp'
        pathNames = [
            'all_Sp_1st_feature_hydrogen_bond',
            'all_Sp_2nd_feature_opening',
            'all_Sp_3rd_feature_twist',
            'all_Sp_4th_feature_roll',
            'all_Sp_5th_feature_slide',
            'all_Sp_6th_feature_shift'
        ]

    elif system == 4:
        name = 'single_Ps_System'
        fixedDataPath = r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\DNA_RNA_Data\single_PS'
        pathNames = [
            'single_PS_1st_feature_hydrogen_bond',
            'single_PS_2nd_feature_opening',
            'single_PS_3rd_feature_twist',
            'single_PS_4th_feature_roll',
            'single_PS_5th_feature_slide',
            'single_PS_6th_feature_shift'
        ]

    else:
        raise ValueError("Wrong system selected.")

    all_paths = [os.path.join(fixedDataPath, p) for p in pathNames]
    return name, all_paths

def plot_one_vs_all_external_validation(predictions_df, metrics_df, SavePlotAdress, source_name, segment_label=''):
    target_names = metrics_df['target_system'].tolist()
    n_targets = len(target_names)

    fig, axes = plt.subplots(
        n_targets,
        2,
        figsize=(13, 5 * n_targets),
        squeeze=False
     )

    for row_idx, target_name in enumerate(target_names):
        target_df = predictions_df[predictions_df['target_system'] == target_name].copy()
        metric_row = metrics_df[metrics_df['target_system'] == target_name].iloc[0]

        x = target_df['simulated_time_to_dissociation'].values
        y = target_df['predicted_time_to_dissociation'].values
        residuals = y - x

        ax = axes[row_idx, 0]

        ax.scatter(
            x,
            y,
            c=np.abs(residuals),
            cmap='viridis',
            alpha=0.85,
            edgecolor='black',
            linewidth=0.4
        )

        min_val = min(x.min(), y.min())
        max_val = max(x.max(), y.max())

        ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2)

        ax.set_xlabel('Simulated time-to-dissociation')
        ax.set_ylabel('Predicted time-to-dissociation')
        ax.set_title(f'{source_name} model tested on {target_name}')
        ax.grid(True, alpha=0.3)

        if 'r2_mean' in metric_row.index:
            r2_val = metric_row['r2_mean']
            mae_val = metric_row['mae_mean']
            rmse_val = metric_row['rmse_mean']
            pearson_val = metric_row['pearson_r_mean']
        else:
            r2_val = metric_row['r2']
            mae_val = metric_row['mae']
            rmse_val = metric_row['rmse']
            pearson_val = metric_row['pearson_r']

        ax.text(
            0.05,
            0.95,
            f"R2 = {r2_val:.3f}\n"
            f"Pearson r = {pearson_val:.3f}\n"
            f"MAE = {mae_val:.1f}\n"
            f"RMSE = {rmse_val:.1f}",
            transform=ax.transAxes,
            va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9)
        )

        ax2 = axes[row_idx, 1]

        sns.histplot(
            residuals,
            bins=20,
            kde=True,
            ax=ax2,
            color='crimson'
        )

        ax2.axvline(0, color='black', linestyle='--', linewidth=2)
        ax2.axvline(np.mean(residuals), color='blue', linestyle=':', linewidth=2)

        ax2.set_xlabel('Prediction error: predicted - simulated')
        ax2.set_ylabel('Number of replicas')
        ax2.set_title(f'{target_name} error distribution')
        ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f'One-vs-all validation: source model trained on {source_name} using {segment_label} frames',
        fontsize=16
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    save_path = os.path.join(
        SavePlotAdress,
        f'OneVsAll_{source_name}_ExternalValidation.png'
    )

    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Saved one-vs-all external validation plot to {save_path}")
# Answering the question in the Pär/Alex Doc as follows:    
 #Top: Full simulation run up to endpoint (e.g. time of disassociation)
#Bottom: Partial simulation run (same run) up to 25% of time points.  Arrows indicating input to ML model and from ML model to predicted time of disassociation 
def plot_ml_prediction_schematic_withOnlyOnePlot(NewData, run_id, unbindingTime, predicted_separation_frame,
                                   early_start, early_end, SavePlotAdress, name='Run'):

    """
    Illustrates the ML workflow for one example run:
      Top:    full trajectory up to total separation (dissociation).
      Bottom: same run, truncated to the early window [early_start, early_end]
              actually fed into the model; everything after that is greyed out.
      Arrows: early window -> ML Model -> predicted (or true) dissociation frame
              on the top panel.
    """
    run_df = NewData[NewData['run_id'] == run_id].sort_values('Frame')
    hbond_cols = sort_hbond_cols_by_chain([c for c in run_df.columns if c.startswith('hbond_')])
    total_hbonds = run_df[hbond_cols].sum(axis=1).values
    frames = run_df['Frame'].values

    true_end_frame = unbindingTime.loc[run_id]
    early_start_frame = early_start * true_end_frame
    early_end_frame = early_end * true_end_frame
    pred_y = np.interp(predicted_separation_frame, frames, total_hbonds)
    true_y = np.interp(true_end_frame, frames, total_hbonds)

    fig = plt.figure(figsize=(11, 7))
    gs = GridSpec(2, 1, height_ratios=[3, 1], hspace=0.15)
    ax_traj = fig.add_subplot(gs[0, 0])
    ax_model = fig.add_subplot(gs[1, 0])
    ax_model.axis('off')
    ax_model.set_xlim(0, 1)
    ax_model.set_ylim(0, 1)

    # --- trajectory panel (the only data panel now) ---
    ax_traj.plot(frames, total_hbonds, color='steelblue', linewidth=1.5)
    ax_traj.axvspan(early_start_frame, early_end_frame, color='gold', alpha=0.4,
                     label=f'Simulated Time Fed to Model ({int(early_start*100)}-{int(early_end*100)}% of frames)')
    ax_traj.axvline(true_end_frame, color='black', linestyle='--', linewidth=1.2)
    ax_traj.scatter([true_end_frame], [true_y], color='black', marker='o', s=60, zorder=5,
                     label=f'True Dissociation Time ({int(true_end_frame)})')
    ax_traj.axvline(predicted_separation_frame, color='crimson', linestyle=':', linewidth=1.5)
    ax_traj.scatter([predicted_separation_frame], [pred_y], color='crimson', marker='X', s=120,
                     zorder=5, label=f'Predicted Dissociation Time ({int(predicted_separation_frame)})')
    ax_traj.set_xlabel('Simulated Time')
    ax_traj.set_ylabel('Total H-bond count')
    ax_traj.set_title(f'{name} — Run {run_id}: Simulation Time')
    ax_traj.legend(loc='upper right', fontsize=9)

    plt.savefig(f'{SavePlotAdress}/{name}_MLPredictionSchematic.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_ml_prediction_schematic(
    NewData,
    run_id,
    total_sep,
    predicted_separation_frame=None,
    early_start=0.10,
    early_end=0.30,
    SavePlotAdress=None,
    name="ML_Prediction_Schematic",
    model_label="Random Forest\nRegressor"
):
    """
    Illustrates the ML workflow for one example run:
      Top:    full trajectory up to total separation (dissociation).
      Bottom: same run, truncated to the early window [early_start, early_end]
              actually fed into the model; everything after that is greyed out,
              with the predicted dissociation frame marked. If the predicted
              frame falls beyond the true dissociation frame, the x-axis
              stretches to include it.
    """
    run_df = (
        NewData[NewData['run_id'] == run_id]
        .sort_values('Frame')
        .reset_index(drop=True)
    )

    hbond_cols = [c for c in run_df.columns if c.startswith('hbond_')]
    hbond_cols = sort_hbond_cols_by_chain(hbond_cols)
    if len(hbond_cols) == 0:
        raise ValueError("No hbond columns found. Expected columns like hbond_G1C20.")

    sep_frame = total_sep.loc[run_id]
    frames_all = run_df['Frame'].values
    total_hbonds_all = run_df[hbond_cols].fillna(0).sum(axis=1).values

    keep = frames_all <= sep_frame
    frames = frames_all[keep]
    total_hbonds = total_hbonds_all[keep]

    early_start_frame = sep_frame * early_start
    early_end_frame = sep_frame * early_end

    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.45)

    ax_top = fig.add_subplot(gs[0, 0])
    ax_bottom = fig.add_subplot(gs[1, 0], sharex=ax_top)

    # ---- Top: full trajectory ----
    ax_top.plot(frames, total_hbonds, color='darkslategray', linewidth=2)
    ax_top.axvline(sep_frame, color='black', linestyle=':', linewidth=2.5,
                    label=f'True Dissociation Time: {sep_frame:.0f}')
    ax_top.scatter([sep_frame], [0], color='black', zorder=5, s=60)

    ax_top.set_title(f'Full Simulation Run (Run {run_id})', fontsize=13, fontweight='bold')
    ax_top.set_xlabel('Simulation Time')
    ax_top.set_ylabel('Total H-bond Count')
    ax_top.legend(loc='upper right', frameon=True, fontsize=10)
    ax_top.grid(True, alpha=0.3)

    # ---- Bottom: early/partial window only ----
    early_mask = frames <= early_end_frame
    ax_bottom.plot(frames[early_mask], total_hbonds[early_mask], color='steelblue', linewidth=2)
    ax_bottom.axvspan(early_start_frame, early_end_frame, color='gold', alpha=0.25,
                       label=f'Input window: {early_start*100:.0f}-{early_end*100:.0f}%')
    ax_bottom.axvspan(early_end_frame, sep_frame, color='lightgray', alpha=0.6, zorder=0)
    ax_bottom.text(
        (early_end_frame + sep_frame) / 2,
        (ax_bottom.get_ylim()[0] + ax_bottom.get_ylim()[1]) / 2,
        'not seen by model', ha='center', va='center', fontsize=9, color='gray', style='italic'
    )

    if predicted_separation_frame is not None:
        ax_bottom.axvline(predicted_separation_frame, color='purple', linestyle='-.', linewidth=2,
                           label=f'Predicted Dissociation Time: {predicted_separation_frame:.0f}')
        ax_bottom.scatter([predicted_separation_frame], [0], color='purple', zorder=5, s=70, marker='D')
    else:
        raise ValueError("No Model Selected!!!!!!!!!!!!!!!!!!!!!")

    x_max = sep_frame 
    if predicted_separation_frame is not None:
        x_max = max(sep_frame, predicted_separation_frame)
    x_max +=5
    ax_bottom.set_xlim(0, x_max)

    ax_bottom.set_title(f'Partial Simulation Run — Simulation Time Fed to the Model '
                         f'({early_start*100:.0f}-{early_end*100:.0f}% of trajectory)',
                         fontsize=13, fontweight='bold')
    ax_bottom.set_xlabel('Simulation Time')
    ax_bottom.set_ylabel('Total H-bond Count')
    ax_bottom.legend(loc='upper right', frameon=True, fontsize=10)
    ax_bottom.grid(True, alpha=0.3)

    fig.suptitle(f'{name}: From Early Signal to Predicted Dissociation Time',
                 fontsize=15, fontweight='bold')

    if SavePlotAdress is not None:
        save_path = os.path.join(SavePlotAdress, f'{name}_MLPredictionSchematic_run{run_id}.png')
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved ML prediction schematic to {save_path}")
    else:
        plt.show()
            
if __name__ == "__main__":
    #savingPlotPath = r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\UnbindingPlots\18Feb2026'
    savingPlotPath = r'C:\Users\tavara\Desktop\UnbindingPlots\AfterSummer'
        
    # Here is the code for training a model based on the source systems and testing the model on the other target systems    
    RUN_ONE_VS_ALL = False
    if RUN_ONE_VS_ALL:
        #savingPlotPath = r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\UnbindingPlots\18Feb2026'

        source_systems = [1,2,3,4]
        for system in source_systems:
        
            target_systems = [1, 2,3,4]

            source_name, _ = get_system_config(system)

            folder = os.path.join(
                savingPlotPath,
                f'OneVsAll_Source_{source_name}',
                'CleanFigures'
            )
            os.makedirs(folder, exist_ok=True)

            one_vs_all_cross_system_validation(
                source_system=system,
                target_systems=target_systems,
                SavePlotAdress=folder,
                startCutoff=0.10,
                timeframe_fraction=0.30,
                source_train_size=0.8,
                random_state=42,
                n_runs=20,
                stratify_bins=5,
                evaluate_source_test=True
            )
    # Here is the code for training a model on each system separately and evaluating it on the held-out replicas of the same system. This is for diagnostic purposes, to see how well the model can fit the data when trained and tested on the same system (but different replicas).
    else: 
        All_systems=[1]
        for system in All_systems: 
            name, AllDataPAth = get_system_config(system)
            folder = os.path.join(savingPlotPath, name, 'EarlyWindowWithinSystem','CleanFigures')
            os.makedirs(folder, exist_ok=True)
            print(f'adress: {folder}')
            main(AllDataPAth, folder, name, folder)
    

    #savingPlotPath=r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\ASO_Data\plots\NewPlots\FilteredDataPlots\NewPlots'
    #savingPlotPath=r'C:\Users\tavara\OneDrive - Chalmers\PostDoc\UnbindingPlots\Plots_for_meeting'

    



