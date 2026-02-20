"""
1_preprocessing.py - Caricamento e Preprocessing dei Dati Clinici Heart Failure

Questo modulo si occupa di:
- Caricare il file CSV del dataset Heart Failure Prediction
- Exploratory Data Analysis (EDA): distribuzione target, feature cliniche
- Gestione missing values (Cholesterol=0, RestingBP=0 sono valori mancanti)
- Encoding variabili categoriali
- Feature engineering clinico (gruppi eta', rischio colesterolo/pressione, interazioni)
- Esportare i dati preprocessati per il modulo di apprendimento

Ingegneria della Conoscenza - UNIBA 24/25
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Percorsi
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def load_data():
    """Carica il file CSV del dataset Heart Failure Prediction"""
    print("   Caricamento dataset Heart Failure Prediction...")

    df = pd.read_csv(DATA_DIR / "heart.csv")

    print(f"   Pazienti: {len(df)}")
    print(f"   Feature: {df.columns.tolist()}")

    return df


def exploratory_data_analysis(df):
    """
    Analisi esplorativa dei dati (EDA):
    - Distribuzione della variabile target (HeartDisease)
    - Distribuzione delle feature cliniche
    - Bilanciamento delle classi
    - Correlazioni tra feature
    """
    print("\n   Exploratory Data Analysis...")

    RESULTS_DIR.mkdir(exist_ok=True)

    # --- Distribuzione del target ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    target_counts = df['HeartDisease'].value_counts()
    axes[0].bar(['Sano (0)', 'Malattia (1)'], target_counts.values,
                color=['#2ecc71', '#e74c3c'], edgecolor='white')
    axes[0].set_ylabel('Frequenza')
    axes[0].set_title('Distribuzione HeartDisease')
    for i, v in enumerate(target_counts.values):
        axes[0].text(i, v + 5, f'{v} ({v/len(df)*100:.1f}%)', ha='center', fontweight='bold')

    # Distribuzione per eta'
    df[df['HeartDisease'] == 0]['Age'].hist(bins=20, alpha=0.6, label='Sano', color='#2ecc71', ax=axes[1])
    df[df['HeartDisease'] == 1]['Age'].hist(bins=20, alpha=0.6, label='Malattia', color='#e74c3c', ax=axes[1])
    axes[1].set_xlabel('Eta\'')
    axes[1].set_ylabel('Frequenza')
    axes[1].set_title('Distribuzione Eta\' per Classe')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'eda_distribuzione_target.png', dpi=150)
    plt.close()

    # --- Statistiche ---
    n_positive = (df['HeartDisease'] == 1).sum()
    n_negative = (df['HeartDisease'] == 0).sum()
    print(f"   Distribuzione target:")
    print(f"      HeartDisease=0 (sano): {n_negative} ({n_negative/len(df)*100:.1f}%)")
    print(f"      HeartDisease=1 (malattia): {n_positive} ({n_positive/len(df)*100:.1f}%)")
    print(f"      Rapporto: {n_positive/n_negative:.2f}")

    # --- Feature numeriche ---
    numeric_cols = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
    print(f"\n   Statistiche feature numeriche:")
    for col in numeric_cols:
        print(f"      {col}: media={df[col].mean():.1f}, "
              f"std={df[col].std():.1f}, "
              f"min={df[col].min()}, max={df[col].max()}")
        if col == 'Cholesterol':
            n_zero = (df[col] == 0).sum()
            print(f"         Valori zero (missing): {n_zero} ({n_zero/len(df)*100:.1f}%)")
        if col == 'RestingBP':
            n_zero = (df[col] == 0).sum()
            if n_zero > 0:
                print(f"         Valori zero (missing): {n_zero} ({n_zero/len(df)*100:.1f}%)")

    # --- Feature categoriali ---
    cat_cols = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
    print(f"\n   Distribuzione feature categoriali:")
    for col in cat_cols:
        print(f"      {col}: {df[col].value_counts().to_dict()}")

    # --- Grafici feature cliniche ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # ChestPainType per classe
    ct = pd.crosstab(df['ChestPainType'], df['HeartDisease'])
    ct.plot(kind='bar', ax=axes[0, 0], color=['#2ecc71', '#e74c3c'])
    axes[0, 0].set_title('Tipo Dolore Toracico per Classe')
    axes[0, 0].set_xlabel('')
    axes[0, 0].legend(['Sano', 'Malattia'])

    # Colesterolo per classe
    df.boxplot(column='Cholesterol', by='HeartDisease', ax=axes[0, 1])
    axes[0, 1].set_title('Colesterolo per Classe')
    axes[0, 1].set_xlabel('HeartDisease')
    plt.suptitle('')

    # MaxHR per classe
    df.boxplot(column='MaxHR', by='HeartDisease', ax=axes[0, 2])
    axes[0, 2].set_title('Frequenza Cardiaca Max per Classe')
    axes[0, 2].set_xlabel('HeartDisease')
    plt.suptitle('')

    # RestingBP per classe
    df.boxplot(column='RestingBP', by='HeartDisease', ax=axes[1, 0])
    axes[1, 0].set_title('Pressione a Riposo per Classe')
    axes[1, 0].set_xlabel('HeartDisease')
    plt.suptitle('')

    # ST_Slope per classe
    ct2 = pd.crosstab(df['ST_Slope'], df['HeartDisease'])
    ct2.plot(kind='bar', ax=axes[1, 1], color=['#2ecc71', '#e74c3c'])
    axes[1, 1].set_title('ST Slope per Classe')
    axes[1, 1].set_xlabel('')
    axes[1, 1].legend(['Sano', 'Malattia'])

    # Oldpeak per classe
    df.boxplot(column='Oldpeak', by='HeartDisease', ax=axes[1, 2])
    axes[1, 2].set_title('Oldpeak per Classe')
    axes[1, 2].set_xlabel('HeartDisease')
    plt.suptitle('')

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'eda_feature_cliniche.png', dpi=150)
    plt.close()

    # --- Matrice di correlazione ---
    plt.figure(figsize=(12, 10))
    # Encoding temporaneo per correlazione
    df_corr = df.copy()
    df_corr['Sex'] = (df_corr['Sex'] == 'M').astype(int)
    df_corr['ExerciseAngina'] = (df_corr['ExerciseAngina'] == 'Y').astype(int)
    numeric_for_corr = df_corr.select_dtypes(include=[np.number])
    corr = numeric_for_corr.corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, square=True)
    plt.title('Matrice di Correlazione Feature Cliniche')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'eda_correlazione.png', dpi=150)
    plt.close()

    print(f"\n   Salvati grafici EDA in results/")


def handle_missing_values(df):
    """
    Gestione dei valori mancanti.

    Nel dataset Heart Failure Prediction:
    - Cholesterol=0 indica un valore mancante (colesterolo 0 non e' clinicamente possibile)
    - RestingBP=0 indica un valore mancante (pressione 0 non e' possibile)

    Strategia: imputazione con la mediana stratificata per HeartDisease
    (piu' robusta della media, preserva la distribuzione per classe).
    """
    print("\n   Gestione valori mancanti...")

    df = df.copy()

    # Converti in float per imputazione
    df['Cholesterol'] = df['Cholesterol'].astype(float)
    df['RestingBP'] = df['RestingBP'].astype(float)

    # Cholesterol = 0 -> missing
    n_chol_zero = (df['Cholesterol'] == 0).sum()
    if n_chol_zero > 0:
        print(f"   Cholesterol=0 (missing): {n_chol_zero} ({n_chol_zero/len(df)*100:.1f}%)")
        for cls in [0, 1]:
            mask = (df['Cholesterol'] == 0) & (df['HeartDisease'] == cls)
            median_val = df[(df['Cholesterol'] > 0) & (df['HeartDisease'] == cls)]['Cholesterol'].median()
            df.loc[mask, 'Cholesterol'] = median_val
            print(f"      Classe {cls}: imputati con mediana = {median_val:.0f}")

    # RestingBP = 0 -> missing
    n_bp_zero = (df['RestingBP'] == 0).sum()
    if n_bp_zero > 0:
        print(f"   RestingBP=0 (missing): {n_bp_zero} ({n_bp_zero/len(df)*100:.1f}%)")
        for cls in [0, 1]:
            mask = (df['RestingBP'] == 0) & (df['HeartDisease'] == cls)
            median_val = df[(df['RestingBP'] > 0) & (df['HeartDisease'] == cls)]['RestingBP'].median()
            df.loc[mask, 'RestingBP'] = median_val
            print(f"      Classe {cls}: imputati con mediana = {median_val:.0f}")

    return df


def encode_categoricals(df):
    """
    Encoding delle variabili categoriali:
    - Sex: M=1, F=0 (binario)
    - ChestPainType: one-hot (ATA, NAP, ASY, TA)
    - RestingECG: one-hot (Normal, ST, LVH)
    - ExerciseAngina: Y=1, N=0 (binario)
    - ST_Slope: one-hot (Up, Flat, Down)
    """
    print("\n   Encoding variabili categoriali...")

    df = df.copy()

    # Binary encoding
    df['Sex'] = (df['Sex'] == 'M').astype(int)
    df['ExerciseAngina'] = (df['ExerciseAngina'] == 'Y').astype(int)

    # One-hot encoding - ChestPainType
    for val in ['ATA', 'NAP', 'ASY', 'TA']:
        df[f'ChestPain_{val}'] = (df['ChestPainType'] == val).astype(int)

    # One-hot encoding - RestingECG
    for val in ['Normal', 'ST', 'LVH']:
        df[f'ECG_{val}'] = (df['RestingECG'] == val).astype(int)

    # One-hot encoding - ST_Slope
    for val in ['Up', 'Flat', 'Down']:
        df[f'Slope_{val}'] = (df['ST_Slope'] == val).astype(int)

    # Rimuovi colonne categoriali originali
    df = df.drop(columns=['ChestPainType', 'RestingECG', 'ST_Slope'])

    print(f"   Encoding completato: {len(df.columns)} colonne totali")
    print(f"   Colonne: {df.columns.tolist()}")

    return df


def feature_engineering(df):
    """
    Feature engineering basato su conoscenza clinica:

    1. Gruppi di eta' (giovane/medio/anziano) - soglie cliniche standard
    2. Rischio colesterolo (normale/borderline/alto) - soglie NCEP ATP III
    3. Rischio pressione (normale/elevata/ipertensione) - soglie ACC/AHA
    4. Fascia frequenza cardiaca (bassa/normale/alta)
    5. Interazioni: eta' x colesterolo, eta' x MaxHR
    6. Indice di rischio composito semplificato
    """
    print("\n   Feature engineering clinico...")

    df = df.copy()

    # 1. Gruppi di eta' (soglie cliniche)
    df['age_giovane'] = (df['Age'] < 45).astype(int)
    df['age_medio'] = ((df['Age'] >= 45) & (df['Age'] < 60)).astype(int)
    df['age_anziano'] = (df['Age'] >= 60).astype(int)

    # 2. Rischio colesterolo (NCEP ATP III: <200 desiderabile, 200-239 borderline, >=240 alto)
    df['chol_normale'] = (df['Cholesterol'] < 200).astype(int)
    df['chol_borderline'] = ((df['Cholesterol'] >= 200) & (df['Cholesterol'] < 240)).astype(int)
    df['chol_alto'] = (df['Cholesterol'] >= 240).astype(int)

    # 3. Rischio pressione (ACC/AHA: <120 normale, 120-129 elevata, >=130 ipertensione)
    df['bp_normale'] = (df['RestingBP'] < 120).astype(int)
    df['bp_elevata'] = ((df['RestingBP'] >= 120) & (df['RestingBP'] < 130)).astype(int)
    df['bp_ipertensione'] = (df['RestingBP'] >= 130).astype(int)

    # 4. Fascia frequenza cardiaca max (rispetto a 220-eta')
    df['hr_target'] = 220 - df['Age']
    df['hr_ratio'] = df['MaxHR'] / df['hr_target']
    df['hr_bassa'] = (df['hr_ratio'] < 0.6).astype(int)
    df['hr_normale'] = ((df['hr_ratio'] >= 0.6) & (df['hr_ratio'] < 0.85)).astype(int)
    df['hr_alta'] = (df['hr_ratio'] >= 0.85).astype(int)

    # 5. Interazioni clinicamente rilevanti
    df['age_x_chol'] = df['Age'] * df['Cholesterol'] / 1000  # normalizzato
    df['age_x_maxhr'] = df['Age'] * df['MaxHR'] / 1000  # normalizzato
    df['age_x_oldpeak'] = df['Age'] * df['Oldpeak'] / 10  # normalizzato
    df['bp_x_chol'] = df['RestingBP'] * df['Cholesterol'] / 10000  # normalizzato

    # 6. Conteggio fattori di rischio classici
    df['num_risk_factors'] = (
        (df['Age'] >= 55).astype(int) +
        (df['Sex'] == 1).astype(int) +  # Sesso maschile
        (df['Cholesterol'] >= 240).astype(int) +
        (df['RestingBP'] >= 140).astype(int) +
        (df['FastingBS'] == 1).astype(int) +  # Glicemia a digiuno alta
        (df['ExerciseAngina'] == 1).astype(int)
    )

    # Pulizia colonne temporanee
    df = df.drop(columns=['hr_target'])

    n_new = len(df.columns)
    print(f"   Feature engineering completato: {n_new} colonne totali")

    return df


def create_training_dataset(df):
    """
    Prepara il dataset finale per il training del modello.

    Target: HeartDisease (1=malattia cardiaca, 0=sano)
    Feature: tutte le colonne tranne HeartDisease e identificatori
    """
    print("\n   Creazione dataset di training...")

    # Lista feature (tutto tranne il target)
    exclude_cols = ['HeartDisease']
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    # Assegna un ID paziente
    df = df.copy()
    df['patient_id'] = range(1, len(df) + 1)

    print(f"   Dataset: {len(df)} pazienti")
    print(f"   Features: {len(feature_cols)}")
    print(f"   Distribuzione target: {df['HeartDisease'].value_counts().to_dict()}")

    return df, feature_cols


def save_preprocessed_data(df, feature_cols):
    """Salva i dati preprocessati"""
    print("\n   Salvataggio dati preprocessati...")

    RESULTS_DIR.mkdir(exist_ok=True)

    df.to_csv(RESULTS_DIR / "training_data.csv", index=False)

    with open(RESULTS_DIR / "feature_cols.txt", 'w') as f:
        f.write('\n'.join(feature_cols))

    print(f"   File salvati in {RESULTS_DIR}")


def main():
    """Esegue il pipeline completo di preprocessing"""
    print("=" * 60)
    print("   PREPROCESSING DATASET HEART FAILURE PREDICTION")
    print("=" * 60)

    # 1. Carica dati
    df = load_data()

    # 2. EDA
    exploratory_data_analysis(df)

    # 3. Gestione missing values
    df = handle_missing_values(df)

    # 4. Encoding categoriali
    df = encode_categoricals(df)

    # 5. Feature engineering
    df = feature_engineering(df)

    # 6. Crea dataset training
    df_training, feature_cols = create_training_dataset(df)

    # 7. Salva dati
    save_preprocessed_data(df_training, feature_cols)

    print("\n" + "=" * 60)
    print("   PREPROCESSING COMPLETATO!")
    print("=" * 60)

    return df_training, feature_cols


if __name__ == "__main__":
    main()
