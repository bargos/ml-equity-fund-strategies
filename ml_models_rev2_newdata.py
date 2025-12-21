import pandas as pd
import numpy as np
from pycaret.classification import *
from sklearn.metrics import confusion_matrix
from datetime import datetime

# -------------------------------------------------------------------------
# LOGGING SETUP
# -------------------------------------------------------------------------
logfile = f"log_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
log = open(logfile, "w")

def section(title):
    logprint("\n" + "="*70)
    logprint(f"### {title}")
    logprint("="*70 + "\n")

def subsection(title):
    logprint("\n" + "-"*50)
    logprint(f">>> {title}")
    logprint("-"*50 + "\n")

def major_section(title):
    logprint("\n" + "#" * 90)
    logprint(f"########## {title} ##########")
    logprint("#" * 90 + "\n")

def logprint(*args, **kwargs):
    print(*args, **kwargs)
    print(*args, **kwargs, file=log)


section("MODEL RUN STARTED")
logprint(f"Timestamp: {datetime.now()}")
logprint("=" * 60)

# -------------------------------------------------------------------------
# ORIGINAL CODE (unchanged logic)
# -------------------------------------------------------------------------

df_initial_rev1 = pd.read_csv("Final_Database_rev2.csv")

periods = ['1M', '3M', '6M', '12M', '24M']
metrics = ['Retorno', 'Volatilidade', 'Beta', 'Tracking_Error', 'Sharpe', 'Information']
required_columns = ['CNPJ_FUNDO', 'DENOM_COMERC', 'CLASSE', 'Ano_Mes'] + [
    f'{metric}_{period}' for period in periods for metric in metrics
]

df_aux_rev1 = df_initial_rev1[required_columns].copy()
df_aux_rev1 = df_aux_rev1.groupby(['CNPJ_FUNDO','DENOM_COMERC','CLASSE','Ano_Mes']).last().reset_index()
df_aux_rev1 = df_aux_rev1.dropna()

df_aux_rev1['Ano_Mes'] = pd.to_datetime(df_aux_rev1['Ano_Mes'], errors='coerce') \
                          .dt.strftime('%Y-%m')

df_aux = df_aux_rev1[required_columns].copy()
df_aux = df_aux[df_aux['CLASSE'] == 'Ações']
df_aux = df_aux[df_aux['Ano_Mes'] >= '2019-01']
df_aux = df_aux[df_aux['Ano_Mes'] <= '2025-10']

df_aux2 = df_aux.copy()
df_aux2['Target_1M'] = np.nan
df_aux2['Target_3M'] = np.nan

months = pd.date_range(start='2019-01-01', end='2025-10-31', freq='MS').strftime('%Y-%m')

for month in months:
    current_month = month
    next_month = pd.to_datetime(month) + pd.DateOffset(months=1)
    next_month_str = next_month.strftime('%Y-%m')

    cpj01 = df_aux[df_aux['Ano_Mes'] == current_month]['CNPJ_FUNDO']
    cpj02 = df_aux[df_aux['Ano_Mes'] == next_month_str]['CNPJ_FUNDO']

    common_cnpjs = set(cpj01) & set(cpj02)

    for tdm in ['1M', '3M']:
        current_data = df_aux[
            (df_aux['Ano_Mes'] == current_month) & 
            (df_aux['CNPJ_FUNDO'].isin(common_cnpjs))
        ]

        next_data = df_aux[
            (df_aux['Ano_Mes'] == next_month_str) & 
            (df_aux['CNPJ_FUNDO'].isin(common_cnpjs))
        ]

        df_aux2.loc[current_data.index, f'Target_{tdm}'] = next_data[f'Retorno_{tdm}'].values

df_final = df_aux2.dropna().reset_index(drop=True).copy()

# MODELING
treino_data_list = ['2024-09', '2024-12', '2025-03', '2025-06']
unseen_data_list = ['2024-10', '2025-01', '2025-04', '2025-07']

# Run over both lists
for treino_data, unseen_data in zip(treino_data_list, unseen_data_list):

    major_section(f"=== MAIN RUN → TREINO: {treino_data}  |  UNSEEN: {unseen_data} ===")

    logprint("treino_data:", treino_data)
    logprint("unseen_data:", unseen_data)

    # -------------------------------------------------------------------------
    # FILTER ML DATA
    # -------------------------------------------------------------------------
    df_ml = df_final[df_final['Ano_Mes'] <= treino_data].copy()

    # -------------------------------------------------------------------------
    # LABELS 1M and 3M
    # -------------------------------------------------------------------------
    for tdm in ['1M', '3M']:
        mean_val = df_ml[f'Target_{tdm}'].mean()
        std_val = df_ml[f'Target_{tdm}'].std()

        threshold_low  = mean_val - 0.5 * std_val
        threshold_high = mean_val + 0.5 * std_val

        df_ml[f'Cluster_{tdm}'] = np.where(
            df_ml[f'Target_{tdm}'] < threshold_low, 0,
            np.where(df_ml[f'Target_{tdm}'] > threshold_high, 2, 1)
        )

    # -------------------------------------------------------------------------
    # LOOP: 1M MODEL + 3M MODEL
    # -------------------------------------------------------------------------
    for tdm in ['1M', '3M']:

        if tdm == '1M':
            remove_feat = [
                'CNPJ_FUNDO','DENOM_COMERC','CLASSE','Ano_Mes',
                'Retorno_1M','Target_1M', 'Target_3M', 'Cluster_3M'
            ]
        else:
            remove_feat = [
                'CNPJ_FUNDO','DENOM_COMERC','CLASSE','Ano_Mes',
                'Retorno_3M','Target_1M', 'Target_3M', 'Cluster_1M'
            ]

        # =====================================================================
        # MODEL SECTION
        # =====================================================================
        section(f"{tdm}-MODEL")

        # ---------------------------------------------------------------------
        # DESCRIPTIVE STATISTICS
        # ---------------------------------------------------------------------
        section("DESCRIPTIVE STATISTICS")

        overall = df_ml[[f'Target_{tdm}']].describe()
        cluster0 = df_ml[df_ml[f'Cluster_{tdm}'] == 0][f'Target_{tdm}'].describe()
        cluster1 = df_ml[df_ml[f'Cluster_{tdm}'] == 1][f'Target_{tdm}'].describe()
        cluster2 = df_ml[df_ml[f'Cluster_{tdm}'] == 2][f'Target_{tdm}'].describe()

        summary = pd.concat([overall, cluster0, cluster1, cluster2], axis=1)
        summary.columns = ['Overall', 'Cluster 0', 'Cluster 1', 'Cluster 2']

        logprint(summary)

        # ---------------------------------------------------------------------
        # PYCARET SETUP
        # ---------------------------------------------------------------------
        section("PYCARET SETUP")

        df_ml['Ano_Mes'].unique()
        
        s = setup(
            df_ml, 
            target=f'Cluster_{tdm}', 
            session_id=123, 
            transformation=True, 
            transformation_method='quantile', 
            train_size=0.8,
            ignore_features=remove_feat,
        )

        # ---------------------------------------------------------------------
        # MODEL TRAINING
        # ---------------------------------------------------------------------
        section("MODEL TRAINING: RANDOM FOREST")

        rf = create_model('rf')

        
        # Get cross-validation results as a DataFrame
        cv_results = pull()  # This pulls the cross-validation results DataFrame

        # Save the results to a CSV file
        # cv_results.to_csv(f'{logfile}_{treino_data}_{tdm}_cv_results.csv', index=False)
        
        subsection("CV Results")
        logprint(cv_results)
        
        # Get the hyperparameters as a dictionary
        hyperparameters = rf.get_params()

        # Convert the hyperparameters into a DataFrame for easier storage or inspection
        hyperparameters_df = pd.DataFrame(hyperparameters.items(), columns=['Hyperparameter', 'Value'])

        # hyperparameters_df.to_csv(f'{logfile}_{treino_data}_{tdm}_hyp_results.csv', index=False)
        
        subsection("Hyperparam Results")
        logprint(hyperparameters_df)

        predictions = predict_model(rf)
        y_true = predictions[f'Cluster_{tdm}']
        y_pred = predictions['prediction_label']

        cm = confusion_matrix(y_true, y_pred)

        subsection("Feature Names")
        logprint(list(rf.feature_names_in_))

        subsection("Feature Importances")
        for name, imp in zip(rf.feature_names_in_, rf.feature_importances_):
            logprint(f"{name}: {imp:.6f}")

        subsection("Confusion Matrix")
        logprint(pd.DataFrame(cm))

        # ---------------------------------------------------------------------
        # FINAL MODEL
        # ---------------------------------------------------------------------
        final_rf = finalize_model(rf)

        # ---------------------------------------------------------------------
        # UNSEEN PREDICTIONS
        # ---------------------------------------------------------------------
        section(f"UNSEEN PREDICTIONS FOR {unseen_data} - {tdm}-MODEL")

        df_unseen_1 = df_final[df_final['Ano_Mes'] == unseen_data].copy()
        df_unseen_1.reset_index(inplace=True)

        unseen_predictions_rf = predict_model(final_rf, data=df_unseen_1)

        filtered_df = unseen_predictions_rf[
            unseen_predictions_rf['prediction_label'] == 2
        ]
        sorted_df = filtered_df[
            ['CNPJ_FUNDO', 'DENOM_COMERC', f'Retorno_{tdm}', f'Volatilidade_{tdm}', 
            'prediction_label', 'prediction_score']
        ].sort_values(by=[f'Volatilidade_{tdm}', f'Retorno_{tdm}'], ascending=True)
        subsection("TOP SELECTED FUNDS (Cluster = 2) - VOLATILITY MIN")
        logprint(sorted_df.head(6))
        
        # escolha baseada no retorno max
        sorted_df = filtered_df[
            ['CNPJ_FUNDO', 'DENOM_COMERC', f'Retorno_{tdm}', f'Volatilidade_{tdm}', 
            'prediction_label', 'prediction_score']
        ].sort_values(by=[f'Retorno_{tdm}'], ascending=False)


        subsection("TOP SELECTED FUNDS (Cluster = 2) - RETURN MAX")
        logprint(sorted_df.head(6))

    # -------------------------------------------------------------------------
    # END OF THIS MAIN RUN
    # -------------------------------------------------------------------------
    major_section("=== END OF MAIN RUN ===")

log.close()

print(f"\nLog saved to: {logfile}")
