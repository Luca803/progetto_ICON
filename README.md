# Sistema Intelligente di Diagnosi Malattia Cardiaca

## Progetto per Ingegneria della Conoscenza - UNIBA 24/25

### Descrizione
Sistema di diagnosi e supporto decisionale per malattia cardiaca che integra tre approcci dell'Intelligenza Artificiale:
1. **Apprendimento Supervisionato**: Classificatore per predire la presenza di malattia cardiaca
2. **Ragionamento con Knowledge Base**: Regole Prolog per classificare il rischio cardiovascolare (linee guida ACC/AHA)
3. **Ricerca con CSP**: Constraint Satisfaction Problem per ottimizzare protocolli di trattamento

### Struttura del Progetto
```
PROJECT_MEDICAL/
├── README.md
├── requirements.txt
├── data/
│   └── heart.csv                  # Dataset Heart Failure Prediction (918 pazienti)
├── src/
│   ├── 1_preprocessing.py         # Caricamento e preprocessing dati clinici
│   ├── 2_apprendimento.py         # Machine Learning (classificazione)
│   ├── 3_knowledge_base.pl        # Regole Prolog (diagnosi cardiaca)
│   ├── 4_ragionamento.py          # Interfaccia Python-Prolog
│   ├── 5_ricerca_csp.py           # CSP + Ricerca su Grafo
│   └── main.py                    # Integrazione completa
└── results/
    ├── confusion_matrices_all.png
    ├── roc_curves.png
    ├── confronto_modelli.png
    └── metriche_apprendimento.txt
    └── ... (altri risultati)
```

### Requisiti di sistema

- **Sistema operativo**: testato su **Linux** (Manjaro/Arch)
- **Python**: 3.11
- **SWI-Prolog**: deve essere installato a livello di sistema (richiesto dalla libreria `pyswip`)

Installazione SWI-Prolog su Linux:
```bash
# Arch/Manjaro
sudo pacman -S swi-prolog

# Debian/Ubuntu
sudo apt install swi-prolog
```

### Installazione

1. Clona il repository

2. Crea e attiva un ambiente virtuale Python 3.11:
```bash
python3.11 -m venv venv
source venv/bin/activate
```

3. Installa le dipendenze Python:
```bash
pip install -r requirements.txt
```

### Esecuzione

Assicurarsi di avere il venv attivo (`source venv/bin/activate`) prima di eseguire.

```bash
# Esegui tutto il pipeline
python src/main.py
```

### Dataset
Heart Failure Prediction (918 pazienti, 11 feature cliniche + target)
- Fonte: combinazione di 5 dataset UCI (Cleveland, Hungarian, Switzerland, Long Beach, Statlog)
- Target: HeartDisease (1=presente, 0=assente)
- Feature: Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope

### Autore
- Luca Marinelli (Matricola: 758383) - l.marinelli19@studenti.uniba.it
