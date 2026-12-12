# Deep Learning Project — MLP for Diabetes Prediction

Re-implementing an MLP from **Auvee et al. (2026)** and applying it to the **Diabetes Health Indicators** dataset.

## Paper

**Cardiovascular diagnostic detection using multilayer perceptron approach**
R. B. Z. Auvee et al., *Systems and Soft Computing*, vol. 8, 200490, 2026.
[DOI: 10.1016/j.sasc.2026.200490](https://doi.org/10.1016/j.sasc.2026.200490) (open access)

## Dataset

**Diabetes Health Indicators Dataset** (CDC BRFSS 2015)
[Kaggle link](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)

- File used: `diabetes_binary_5050split_health_indicators_BRFSS2015.csv` (balanced, 70,692 rows)
- Target: `Diabetes_binary` (0 = no diabetes, 1 = prediabetes or diabetes)
- 21 input features (health indicators)

## How to Run

### 1. Clone and install
```bash
git clone https://github.com/Mohammedh564/Deep-Learning-project.git
cd Deep-Learning-project
pip install -r requirements.txt
```

### 2. Datasets
- **Our dataset:** download `diabetes_binary_5050split_health_indicators_BRFSS2015.csv` from the [Kaggle link](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) and place it in `Data/raw/`.
- **Paper's dataset (bonus only):** `cardio_train.csv` from [Kaggle - Cardiovascular Disease (Ulianova)](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset), placed in `Data/paper_raw/` (already included).

### 3. Run the notebooks in order
| # | Notebook | Purpose |
|---|----------|---------|
| 01 | `01_Data_Understanding_and_EDA.ipynb` | EDA, preprocessing, train/val/test split |
| 02 | `02_Baseline_MLP.ipynb` | Train the baseline model (1×32, ReLU) |
| 03 | `03_Paper_MLP.ipynb` | Train the paper's MLP (3×300 and 3×200, tanh) |
| 04 | `04_Evaluation.ipynb` | Final test-set evaluation (run once) |
| 05 | `05_Bonus_Improvement.ipynb` | Bonus: improve the paper's MLP **on the paper's dataset**, 3 seeds |

**Run them in order** — each notebook depends on the outputs of the previous one.

### 4. Demo app (bonus)
Double-click `Run_Demo.bat` (Windows), or run:
```bash
python -m streamlit run app.py
```
Enter the 21 answers and get the predicted probability. Uses the same saved scaler and models as the notebooks.

## Data Split

| Set | Share | Rows |
|-----|-------|------|
| Training | 70% | 49,503 |
| Validation | 15% | 10,594 |
| Test | 15% | 10,595 |

Stratified split, seed = 42. StandardScaler fitted on training data only.

## Models

| Model | Architecture | Parameters | Activation | L2 |
|-------|-------------|------------|------------|-----|
| Baseline | 21 → 32 → 1 | 737 | ReLU | None |
| Paper MLP (main) | 21 → 300 → 300 → 300 → 1 | 187,501 | tanh | 0.001 |
| Paper MLP (variant) | 21 → 200 → 200 → 200 → 1 | 85,001 | tanh | 0.001 |
| Bonus original (paper's data) | 12 → 300 → 300 → 300 → 1 | 184,801 | tanh | 0.001 |
| Bonus improved (paper's data) | 12 → 300 → 300 → 300 → 1 | 184,801 | **ReLU** | 0.001 |

All models: Adam optimizer (lr=0.001), binary cross-entropy, batch size 32, up to 500 epochs, early stopping (patience 10).

## Seeds

| Purpose | Seed |
|---------|------|
| Data split | 42 |
| Main training | 42 |
| Bonus seeds | 42, 123, 7 |

## Project Structure

```
Deep-Learning-project-main/
├── Data/
│   ├── raw/                          # original diabetes CSV
│   ├── paper_raw/                    # paper's cardio_train.csv (bonus)
│   └── processed/                    # scaled train/val/test CSVs + saved scaler
├── models/                           # saved .keras model files
├── notebooks/
│   ├── 01_Data_Understanding_and_EDA.ipynb
│   ├── 02_Baseline_MLP.ipynb
│   ├── 03_Paper_MLP.ipynb
│   ├── 04_Evaluation.ipynb
│   └── 05_Bonus_Improvement.ipynb
├── results/
│   ├── figures/                      # training curves, confusion matrices, ROC
│   ├── results_table.csv
│   ├── detailed_metrics.json
│   ├── bonus_per_seed.csv
│   └── bonus_summary.csv
├── reports/
│   ├── Project_Report.docx           # report (cover sheet + 7 parts + bonus)
│   └── Presentation.pptx
├── app.py                            # Streamlit demo
├── requirements.txt
└── README.md
```

## Results Summary

| Metric | Paper (Table 5) | Baseline (1×32) | Paper MLP (3×300) | Paper MLP (3×200) |
|--------|:-:|:-:|:-:|:-:|
| Accuracy | 0.9450 | **0.7514** | 0.7485 | 0.7459 |
| Precision | 0.9500 | 0.7283 | 0.7264 | 0.7227 |
| Recall | 0.9500 | 0.8012 | 0.7965 | 0.7973 |
| F1 | 0.9500 | **0.7630** | 0.7598 | 0.7582 |
| ROC-AUC | 0.9900 | 0.8287 | **0.8293** | 0.8285 |

> **Note:** Lower accuracy than the paper's 94.5% is expected — different dataset
> (diabetes survey vs. cardiovascular clinical), noisier features, and
> the paper's evaluation protocol is unclear (MLP confusion matrix covers all 70k records).

### Bonus: improving the model on the paper's own dataset (3-seed average, held-out test)

Candidates tried on the validation set (one change each): Dropout 0.3, ReLU instead of tanh, LR schedule.
**ReLU** had the lowest validation loss and was chosen. Then both models were trained with seeds 42, 123, 7.

| Metric | Original (tanh) | Improved (ReLU) | Δ |
|--------|:-:|:-:|:-:|
| Val accuracy | 0.7287 | 0.7315 | +0.0028 |
| Test accuracy | 0.7295 | 0.7344 | +0.0049 |
| Test F1 | 0.7241 | 0.7274 | +0.0033 |
| Test ROC-AUC | 0.7938 | 0.7966 | +0.0028 |
| Epochs | 84 | 62 | −21 |

ReLU is better on every seed and trains faster. On a held-out test set of the paper's own data, neither model is near
the paper's 94.5% (≈73%, close to the 71–74% the paper reports for all its other models), so we could not reproduce that number.

## Tools

- Python 3.14
- TensorFlow 2.22 / Keras 3.16
- pandas, NumPy, scikit-learn, matplotlib, seaborn, Streamlit (exact versions in `requirements.txt`)

## Team

Team number: ______________

| Role | Member | Tasks |
|------|--------|-------|
| 1. Paper lead | | Paper summary, extraction table, report part 1 |
| 2. Data explorer | | EDA, class balance, duplicate/outlier analysis, report part 2 |
| 3. Preprocessing | | Cleaning, split, scaling, report part 3 |
| 4. Paper model | | Implement and train paper's MLP, report part 4 |
| 5. Baseline & tuning | | Baseline model, hyperparameter table |
| 6. Evaluation | | Test metrics, confusion matrices, discussion |
| 7. Repo & bonus | | README, requirements, bonus, presentation |
