"""
2_apprendimento.py - Apprendimento Supervisionato per Diagnosi Malattia Cardiaca

Questo modulo implementa:
- 3 modelli di classificazione: Decision Tree, Random Forest, MLP (Rete Neurale)
- Hyperparameter tuning con GridSearchCV per ogni modello
- Feature selection con SelectKBest (mutual information)
- Cross-validation stratificata 5-fold
- Confronto tabulare di tutti i modelli
- Integrazione con feature derivate dalla KB Prolog (se disponibili)

Ingegneria della Conoscenza - UNIBA 24/25
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
import joblib
import warnings
warnings.filterwarnings('ignore')

# Percorsi
BASE_DIR = Path(__file__).parent.parent
RESULTS_DIR = BASE_DIR / "results"


def load_training_data():
    """Carica il dataset di training preprocessato, con eventuale integrazione feature KB"""
    print("   Caricamento dati di training...")

    df = pd.read_csv(RESULTS_DIR / "training_data.csv")

    with open(RESULTS_DIR / "feature_cols.txt", 'r') as f:
        feature_cols = f.read().strip().split('\n')

    # Integrazione feature derivate dalla KB Prolog (se disponibili)
    kb_features_path = RESULTS_DIR / "kb_derived_features.csv"
    if kb_features_path.exists():
        print("   Integrazione feature derivate dalla KB Prolog...")
        kb_features = pd.read_csv(kb_features_path)
        kb_cols = [c for c in kb_features.columns if c.startswith('kb_')]

        if kb_cols:
            df = df.merge(kb_features, on='patient_id', how='left')
            for col in kb_cols:
                df[col] = df[col].fillna(0).astype(int)
            feature_cols = feature_cols + kb_cols
            print(f"   {len(kb_cols)} feature KB integrate: {kb_cols}")

            # Aggiorna file feature_cols
            with open(RESULTS_DIR / "feature_cols.txt", 'w') as f:
                f.write('\n'.join(feature_cols))

    print(f"   {len(df)} esempi caricati")
    print(f"   {len(feature_cols)} features totali")

    return df, feature_cols


def prepare_data(df, feature_cols, test_size=0.2, random_state=42):
    """Prepara i dati per il training: split e scaling"""
    print("\n   Preparazione dati...")

    X = df[feature_cols].values
    y = df['HeartDisease'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"   Training set: {len(X_train)} esempi")
    print(f"   Test set: {len(X_test)} esempi")
    print(f"   Distribuzione train: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    print(f"   Distribuzione test: {dict(zip(*np.unique(y_test, return_counts=True)))}")

    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ======================================================================
# FEATURE SELECTION
# ======================================================================

def feature_selection(X_train, y_train, feature_cols, k=20):
    """
    Feature selection con SelectKBest e mutual information.

    Seleziona le k feature piu' informative e confronta
    la performance con e senza feature selection.
    """
    print(f"\n   Feature Selection (SelectKBest, k={k})...")

    selector = SelectKBest(score_func=mutual_info_classif, k=min(k, len(feature_cols)))
    selector.fit(X_train, y_train)

    # Score di ogni feature
    scores = selector.scores_
    feature_scores = list(zip(feature_cols, scores))
    feature_scores.sort(key=lambda x: x[1], reverse=True)

    print(f"   Top 10 feature per mutual information:")
    for feat, score in feature_scores[:10]:
        print(f"      {feat}: {score:.4f}")

    # Grafico feature piu' informative
    top_n = min(20, len(feature_scores))
    top_features = feature_scores[:top_n]

    plt.figure(figsize=(12, 8))
    names = [f[0] for f in top_features][::-1]
    values = [f[1] for f in top_features][::-1]
    plt.barh(range(len(names)), values, color='steelblue')
    plt.yticks(range(len(names)), names)
    plt.xlabel('Mutual Information Score')
    plt.title('Top Feature per Mutual Information - Diagnosi Cardiaca')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'feature_selection_mi.png', dpi=150)
    plt.close()
    print(f"   Salvato grafico feature selection")

    selected_mask = selector.get_support()
    selected_features = [f for f, s in zip(feature_cols, selected_mask) if s]

    return selector, selected_features, feature_scores


# ======================================================================
# DEFINIZIONE MODELLI E GRIGLIE PER HYPERPARAMETER TUNING
# ======================================================================

def get_models_and_grids():
    """
    Definisce i modelli e le griglie di iperparametri per GridSearchCV.

    Modelli:
    1. Decision Tree - modello interpretabile, base per random forest
    2. Random Forest - ensemble di alberi (bagging), riduce overfitting
    3. MLP (Rete Neurale) - rete neurale feed-forward, approssimatore universale
    """
    models_grids = {
        'Decision Tree': {
            'model': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
            'params': {
                'max_depth': [5, 15],
                'min_samples_leaf': [3, 10],
                'criterion': ['gini', 'entropy']
            }
        },
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=4),
            'params': {
                'n_estimators': [100, 200],
                'max_depth': [10, 20],
                'min_samples_leaf': [3, 5]
            }
        },
        'MLP (Rete Neurale)': {
            'model': MLPClassifier(random_state=42, max_iter=500, early_stopping=True),
            'params': {
                'hidden_layer_sizes': [(64, 32), (128, 64)],
                'alpha': [0.001, 0.01],
                'activation': ['relu']
            }
        }
    }
    return models_grids


# ======================================================================
# TRAINING CON GRIDSEARCHCV
# ======================================================================

def train_with_gridsearch(X_train, y_train, models_grids):
    """
    Addestra ogni modello con GridSearchCV per trovare
    i migliori iperparametri.

    Per ogni modello:
    - 3-fold stratified cross-validation
    - Scoring: F1 (bilancia precision e recall)
    - Salva i migliori parametri trovati
    """
    print("\n   Hyperparameter Tuning con GridSearchCV...")

    best_models = {}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    for name, config in models_grids.items():
        print(f"\n   [{name}] GridSearchCV in corso...")

        grid = GridSearchCV(
            estimator=config['model'],
            param_grid=config['params'],
            cv=cv,
            scoring='f1',
            n_jobs=4,
            refit=True
        )
        grid.fit(X_train, y_train)

        best_models[name] = {
            'model': grid.best_estimator_,
            'best_params': grid.best_params_,
            'best_cv_score': grid.best_score_
        }

        print(f"   [{name}] Migliori parametri: {grid.best_params_}")
        print(f"   [{name}] Miglior F1 CV: {grid.best_score_:.4f}")

    return best_models


# ======================================================================
# CROSS-VALIDATION RIGOROSA (media +/- std)
# ======================================================================

def cross_validate_models(X, y, best_models, n_splits=5):
    """
    Valutazione rigorosa con 5-fold stratified cross-validation.

    Per ogni fold:
    - Scaling sui dati di training (evita data leakage)
    - Addestramento con i migliori iperparametri trovati da GridSearchCV
    - Valutazione sul fold di test

    Restituisce media e deviazione standard di ogni metrica su tutte le fold.
    """
    print("\n   Valutazione con 5-Fold Stratified Cross-Validation...")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    cv_results = {}
    metrics_names = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

    for name, info in best_models.items():
        print(f"\n   [{name}] Cross-validation {n_splits}-fold...")
        best_params = info['model'].get_params()
        model_class = info['model'].__class__

        fold_metrics = {m: [] for m in metrics_names}

        for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y)):
            X_train_fold, X_test_fold = X[train_idx], X[test_idx]
            y_train_fold, y_test_fold = y[train_idx], y[test_idx]

            # Scaling dentro ogni fold (no data leakage)
            fold_scaler = StandardScaler()
            X_train_scaled = fold_scaler.fit_transform(X_train_fold)
            X_test_scaled = fold_scaler.transform(X_test_fold)

            # Addestramento con migliori iperparametri
            model = model_class(**best_params)
            model.fit(X_train_scaled, y_train_fold)

            # Valutazione
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1]

            fold_metrics['accuracy'].append(accuracy_score(y_test_fold, y_pred))
            fold_metrics['precision'].append(precision_score(y_test_fold, y_pred))
            fold_metrics['recall'].append(recall_score(y_test_fold, y_pred))
            fold_metrics['f1'].append(f1_score(y_test_fold, y_pred))
            fold_metrics['roc_auc'].append(roc_auc_score(y_test_fold, y_prob))

        cv_results[name] = {
            'mean': {m: np.mean(fold_metrics[m]) for m in metrics_names},
            'std': {m: np.std(fold_metrics[m]) for m in metrics_names},
            'folds': fold_metrics
        }

        print(f"   [{name}] Risultati CV (media +/- std):")
        for m in metrics_names:
            print(f"      {m:>10}: {cv_results[name]['mean'][m]:.4f} +/- {cv_results[name]['std'][m]:.4f}")

    return cv_results


# ======================================================================
# STUDIO DI ABLAZIONE KB -> ML
# ======================================================================

def ablation_kb_features(X, y, feature_cols, best_models, n_splits=5):
    """
    Studio di ablazione: confronto performance con e senza feature
    derivate dalla KB Prolog (kb_rischio_alto, kb_profilo_tipico).

    Dimostra il contributo concreto dell'integrazione KB -> ML.
    """
    kb_indices = [i for i, c in enumerate(feature_cols) if c.startswith('kb_')]
    if not kb_indices:
        print("\n   Nessuna feature KB trovata, ablazione non necessaria.")
        return None

    kb_col_names = [feature_cols[i] for i in kb_indices]
    print(f"\n   Studio di Ablazione KB -> ML")
    print(f"   Feature KB rimosse: {kb_col_names}")

    non_kb_indices = [i for i, c in enumerate(feature_cols) if not c.startswith('kb_')]
    X_no_kb = X[:, non_kb_indices]

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    metrics_names = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

    ablation_results = {}

    for name, info in best_models.items():
        best_params = info['model'].get_params()
        model_class = info['model'].__class__

        fold_metrics = {m: [] for m in metrics_names}

        for train_idx, test_idx in cv.split(X_no_kb, y):
            X_train_fold = X_no_kb[train_idx]
            X_test_fold = X_no_kb[test_idx]
            y_train_fold, y_test_fold = y[train_idx], y[test_idx]

            fold_scaler = StandardScaler()
            X_train_scaled = fold_scaler.fit_transform(X_train_fold)
            X_test_scaled = fold_scaler.transform(X_test_fold)

            model = model_class(**best_params)
            model.fit(X_train_scaled, y_train_fold)

            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1]

            fold_metrics['accuracy'].append(accuracy_score(y_test_fold, y_pred))
            fold_metrics['precision'].append(precision_score(y_test_fold, y_pred))
            fold_metrics['recall'].append(recall_score(y_test_fold, y_pred))
            fold_metrics['f1'].append(f1_score(y_test_fold, y_pred))
            fold_metrics['roc_auc'].append(roc_auc_score(y_test_fold, y_prob))

        ablation_results[name] = {
            'mean': {m: np.mean(fold_metrics[m]) for m in metrics_names},
            'std': {m: np.std(fold_metrics[m]) for m in metrics_names}
        }

        print(f"\n   [{name}] Senza feature KB (media +/- std):")
        for m in metrics_names:
            print(f"      {m:>10}: {ablation_results[name]['mean'][m]:.4f} +/- {ablation_results[name]['std'][m]:.4f}")

    return ablation_results


# ======================================================================
# VALUTAZIONE MODELLI (singolo test set per visualizzazioni)
# ======================================================================

def evaluate_model(model, X_test, y_test, model_name):
    """Valuta un modello e restituisce le metriche"""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob)
    }

    return metrics, y_pred, y_prob


def evaluate_all_models(best_models, X_test, y_test):
    """Valuta tutti i modelli sul test set"""
    print("\n   Valutazione modelli sul test set...")

    all_results = {}
    for name, info in best_models.items():
        model = info['model']
        metrics, y_pred, y_prob = evaluate_model(model, X_test, y_test, name)

        all_results[name] = {
            'metrics': metrics,
            'y_pred': y_pred,
            'y_prob': y_prob,
            'model': model,
            'best_params': info['best_params'],
            'best_cv_score': info['best_cv_score']
        }

        print(f"\n   [{name}]")
        print(f"      Accuracy:  {metrics['accuracy']:.4f}")
        print(f"      Precision: {metrics['precision']:.4f}")
        print(f"      Recall:    {metrics['recall']:.4f}")
        print(f"      F1-Score:  {metrics['f1']:.4f}")
        print(f"      ROC-AUC:   {metrics['roc_auc']:.4f}")

    return all_results


def evaluate_with_feature_selection(best_model_name, best_model, selector,
                                     X_train, X_test, y_train, y_test):
    """
    Confronta performance del modello migliore con e senza feature selection.
    """
    print("\n   Confronto con/senza Feature Selection...")

    # Senza feature selection (gia' valutato)
    metrics_full, _, _ = evaluate_model(best_model, X_test, y_test, best_model_name)

    # Con feature selection
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)

    model_selected = best_model.__class__(**best_model.get_params())
    model_selected.fit(X_train_selected, y_train)
    metrics_selected, _, _ = evaluate_model(model_selected, X_test_selected, y_test, best_model_name)

    print(f"   [{best_model_name}] Tutte le feature:")
    print(f"      F1: {metrics_full['f1']:.4f}, AUC: {metrics_full['roc_auc']:.4f}")
    print(f"   [{best_model_name}] Con feature selection:")
    print(f"      F1: {metrics_selected['f1']:.4f}, AUC: {metrics_selected['roc_auc']:.4f}")

    return metrics_full, metrics_selected


# ======================================================================
# VISUALIZZAZIONI
# ======================================================================

def plot_confusion_matrices(all_results, y_test):
    """Confusion matrix per ogni modello in un'unica figura"""
    n_models = len(all_results)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    for ax, (name, results) in zip(axes, all_results.items()):
        cm = confusion_matrix(y_test, results['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Sano', 'Malattia'],
                    yticklabels=['Sano', 'Malattia'])
        ax.set_title(name, fontsize=10)
        ax.set_ylabel('Reale')
        ax.set_xlabel('Predetto')

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'confusion_matrices_all.png', dpi=150)
    plt.close()
    print("   Salvate confusion matrices")


def plot_roc_curves(all_results, y_test):
    """Curve ROC di tutti i modelli sovrapposte"""
    plt.figure(figsize=(10, 8))

    for name, results in all_results.items():
        fpr, tpr, _ = roc_curve(y_test, results['y_prob'])
        auc = results['metrics']['roc_auc']
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Confronto Curve ROC - Diagnosi Malattia Cardiaca')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'roc_curves.png', dpi=150)
    plt.close()
    print("   Salvato grafico ROC curves")


def plot_models_comparison(all_results, cv_results=None):
    """Tabella e grafico di confronto tra tutti i modelli con media +/- std dalla CV"""
    metrics_names = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    model_names = list(all_results.keys())

    # Tabella comparativa (con CV se disponibile)
    comparison_data = []
    for name in model_names:
        row = {'Modello': name}
        if cv_results and name in cv_results:
            for metric in metrics_names:
                row[f'{metric}_mean'] = cv_results[name]['mean'][metric]
                row[f'{metric}_std'] = cv_results[name]['std'][metric]
        else:
            for metric in metrics_names:
                row[f'{metric}_mean'] = all_results[name]['metrics'][metric]
                row[f'{metric}_std'] = 0.0
        comparison_data.append(row)

    comparison_df = pd.DataFrame(comparison_data)
    comparison_df.to_csv(RESULTS_DIR / 'confronto_modelli.csv', index=False)

    # Grafico a barre raggruppate con error bar (std dalla CV)
    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(model_names))
    width = 0.15

    for i, metric in enumerate(metrics_names):
        if cv_results:
            values = [cv_results[name]['mean'][metric] for name in model_names]
            errors = [cv_results[name]['std'][metric] for name in model_names]
            ax.bar(x + i * width, values, width, yerr=errors,
                   label=metric.upper(), capsize=3)
        else:
            values = [all_results[name]['metrics'][metric] for name in model_names]
            ax.bar(x + i * width, values, width, label=metric.upper())

    ax.set_xlabel('Modello')
    ax.set_ylabel('Score')
    title = 'Confronto Metriche - 5-Fold CV (media +/- std)' if cv_results else 'Confronto Metriche'
    ax.set_title(title)
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(model_names, rotation=15, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'confronto_modelli.png', dpi=150)
    plt.close()
    print("   Salvato grafico confronto modelli (con CV)")


# ======================================================================
# SALVATAGGIO RISULTATI
# ======================================================================

def save_results(all_results, feature_cols, feature_scores=None,
                 cv_results=None, ablation_results=None):
    """Salva tutti i risultati in file, inclusi CV e ablazione"""
    with open(RESULTS_DIR / 'metriche_apprendimento.txt', 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("RISULTATI APPRENDIMENTO SUPERVISIONATO - DIAGNOSI CARDIACA\n")
        f.write("=" * 70 + "\n\n")

        # Risultati CV (media +/- std) — sezione principale
        if cv_results:
            f.write("CONFRONTO MODELLI - 5-Fold Stratified Cross-Validation\n")
            f.write("-" * 90 + "\n")
            f.write(f"{'Modello':<25} {'Accuracy':>14} {'Precision':>14} {'Recall':>14} {'F1':>14} {'ROC-AUC':>14}\n")
            f.write("-" * 90 + "\n")

            for name in cv_results:
                m = cv_results[name]['mean']
                s = cv_results[name]['std']
                f.write(f"{name:<25} "
                        f"{m['accuracy']:.4f}+/-{s['accuracy']:.4f} "
                        f"{m['precision']:.4f}+/-{s['precision']:.4f} "
                        f"{m['recall']:.4f}+/-{s['recall']:.4f} "
                        f"{m['f1']:.4f}+/-{s['f1']:.4f} "
                        f"{m['roc_auc']:.4f}+/-{s['roc_auc']:.4f}\n")

            # Risultati per singola fold
            f.write("\n\nRISULTATI PER SINGOLA FOLD\n")
            f.write("-" * 70 + "\n")
            for name in cv_results:
                f.write(f"\n{name}:\n")
                folds = cv_results[name]['folds']
                for fold_idx in range(len(folds['f1'])):
                    f.write(f"  Fold {fold_idx + 1}: "
                            f"Acc={folds['accuracy'][fold_idx]:.4f} "
                            f"Prec={folds['precision'][fold_idx]:.4f} "
                            f"Rec={folds['recall'][fold_idx]:.4f} "
                            f"F1={folds['f1'][fold_idx]:.4f} "
                            f"AUC={folds['roc_auc'][fold_idx]:.4f}\n")

        # Ablazione KB -> ML
        if ablation_results and cv_results:
            f.write("\n\nSTUDIO DI ABLAZIONE: CON vs SENZA FEATURE KB\n")
            f.write("-" * 90 + "\n")
            f.write(f"{'Modello':<25} {'F1 (con KB)':>16} {'F1 (senza KB)':>16} {'Delta F1':>12}\n")
            f.write("-" * 90 + "\n")

            for name in cv_results:
                f1_with = cv_results[name]['mean']['f1']
                f1_without = ablation_results[name]['mean']['f1']
                delta = f1_with - f1_without
                f.write(f"{name:<25} "
                        f"{f1_with:.4f}+/-{cv_results[name]['std']['f1']:.4f}  "
                        f"{f1_without:.4f}+/-{ablation_results[name]['std']['f1']:.4f}  "
                        f"{delta:+.4f}\n")

            f.write("\nDettaglio senza feature KB:\n")
            f.write(f"{'Modello':<25} {'Accuracy':>14} {'Precision':>14} {'Recall':>14} {'F1':>14} {'ROC-AUC':>14}\n")
            f.write("-" * 90 + "\n")
            for name in ablation_results:
                m = ablation_results[name]['mean']
                s = ablation_results[name]['std']
                f.write(f"{name:<25} "
                        f"{m['accuracy']:.4f}+/-{s['accuracy']:.4f} "
                        f"{m['precision']:.4f}+/-{s['precision']:.4f} "
                        f"{m['recall']:.4f}+/-{s['recall']:.4f} "
                        f"{m['f1']:.4f}+/-{s['f1']:.4f} "
                        f"{m['roc_auc']:.4f}+/-{s['roc_auc']:.4f}\n")

        # Singolo test set (per riferimento)
        f.write("\n\nRISULTATI SINGOLO TEST SET (per confusion matrix e ROC)\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Modello':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'ROC-AUC':>10}\n")
        f.write("-" * 70 + "\n")

        for name, results in all_results.items():
            m = results['metrics']
            f.write(f"{name:<25} {m['accuracy']:>10.4f} {m['precision']:>10.4f} "
                    f"{m['recall']:>10.4f} {m['f1']:>10.4f} {m['roc_auc']:>10.4f}\n")

        f.write("\n\nMIGLIORI IPERPARAMETRI (GridSearchCV)\n")
        f.write("-" * 70 + "\n")
        for name, results in all_results.items():
            f.write(f"\n{name}:\n")
            f.write(f"  Parametri: {results['best_params']}\n")
            f.write(f"  Miglior F1 CV: {results['best_cv_score']:.4f}\n")

        if feature_scores:
            f.write("\n\nFEATURE RANKING (Mutual Information)\n")
            f.write("-" * 70 + "\n")
            for i, (feat, score) in enumerate(feature_scores[:30], 1):
                f.write(f"  {i:2}. {feat:<40} {score:.4f}\n")

        f.write(f"\n\nFeatures utilizzate ({len(feature_cols)}):\n")
        for i, feat in enumerate(feature_cols, 1):
            f.write(f"  {i:2}. {feat}\n")

    print("\n   Risultati salvati in metriche_apprendimento.txt")


# ======================================================================
# PIPELINE PRINCIPALE
# ======================================================================

def main():
    """Esegue il pipeline completo di apprendimento supervisionato"""
    print("=" * 60)
    print("   APPRENDIMENTO SUPERVISIONATO")
    print("=" * 60)

    # 1. Carica dati (con eventuale integrazione feature KB)
    df, feature_cols = load_training_data()

    # 2. Prepara dati (split per visualizzazioni su singolo test set)
    X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler = \
        prepare_data(df, feature_cols)

    # 3. Feature selection
    selector, selected_features, feature_scores = feature_selection(
        X_train, y_train, feature_cols, k=20
    )

    # 4. Definisci modelli e griglie
    models_grids = get_models_and_grids()

    # 5. Hyperparameter tuning con GridSearchCV
    best_models = train_with_gridsearch(X_train_scaled, y_train, models_grids)

    # 6. Cross-validation rigorosa con media +/- std (valutazione principale)
    X_all = df[feature_cols].values
    y_all = df['HeartDisease'].values
    cv_results = cross_validate_models(X_all, y_all, best_models, n_splits=5)

    # 7. Studio di ablazione KB -> ML
    ablation_results = ablation_kb_features(
        X_all, y_all, feature_cols, best_models, n_splits=5
    )

    # 8. Valutazione su singolo test set (per confusion matrix e ROC)
    all_results = evaluate_all_models(best_models, X_test_scaled, y_test)

    # 9. Confronto con/senza feature selection per il modello migliore
    best_model_name = max(cv_results, key=lambda k: cv_results[k]['mean']['f1'])
    print(f"\n   Modello migliore per F1 (CV): {best_model_name}")
    evaluate_with_feature_selection(
        best_model_name, all_results[best_model_name]['model'],
        selector, X_train_scaled, X_test_scaled, y_train, y_test
    )

    # 10. Visualizzazioni
    print("\n   Generazione grafici...")
    plot_confusion_matrices(all_results, y_test)
    plot_roc_curves(all_results, y_test)
    plot_models_comparison(all_results, cv_results)

    # 11. Salva risultati (con CV e ablazione)
    save_results(all_results, feature_cols, feature_scores, cv_results, ablation_results)

    # 12. Salva il modello migliore per l'integrazione
    best_model = all_results[best_model_name]['model']
    joblib.dump(best_model, RESULTS_DIR / 'best_model.pkl')
    joblib.dump(scaler, RESULTS_DIR / 'scaler.pkl')
    print(f"\n   Modello migliore ({best_model_name}) salvato in best_model.pkl")

    print("\n" + "=" * 60)
    print("   APPRENDIMENTO COMPLETATO!")
    print("=" * 60)

    # Restituisci il modello migliore per l'integrazione
    return best_model, scaler, feature_cols


if __name__ == "__main__":
    main()
