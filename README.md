# Group Assignment - 扣1送地狱火

Kaggle: https://www.kaggle.com/datasets/anveshparashar/airqualityuci

## 1. Project Overview
This repository contains the integrated group assignment for CDS 525 (Multivariate multi-output time series forecasting on the Air Quality dataset).

The project has been consolidated into one clean folder as required by the course.

## 2. Folder Structure

```text
Group Assignment - 525 Group/
|-- AirQualityUCI.csv
|-- memberA.py
|-- memberB.py
|-- memberC.py
|-- memberD.py
|-- memberE.ipynb
|-- best_model_Huber.h5
|-- best_model_MAE.h5
|-- best_model_MSE.h5
|-- processed_data/
|   |-- cleaned_airquality.csv
|   |-- X_train.npy, y_train.npy
|   |-- X_val.npy, y_val.npy
|   |-- X_test.npy, y_test.npy
|   |-- feature_scaler.pkl
|   |-- target_scaler.pkl
|   `-- preprocessing_notes.txt
|-- memberC_result/
|   |-- loss_comparison_results.csv
|   |-- loss_comparison_results.json
|   `-- loss_comparison_history.png
|-- memberD_result/
|   |-- hyperparameter_sensitivity_results.csv
|   |-- hyperparameter_sensitivity_results.json
|   |-- learning_rate_comparison_Huber.png
|   `-- batch_size_comparison_Huber.png
|-- memberE_result/
|   |-- first_100_samples_prediction_results.csv
|   |-- pollutant_mae_comparison.png
|   `-- prediction_vs_true_comparison.png
`-- requirements.txt
```

## 3. Task Mapping (Member Responsibilities)
- `memberA.py`: Data cleaning, preprocessing, train/validation/test split, scaling, and sequence generation.
- `memberB.py`: Baseline deep learning model training and evaluation.
- `memberC.py`: Loss function comparison (MSE, MAE, Huber) and result export.
- `memberD.py`: Hyperparameter sensitivity analysis (learning rate and batch size) using Huber loss.
- `memberE.ipynb`: First 100 test samples prediction analysis and visualization.
- `memberF_integration.py` & `final_group_report.docx`: Full team code collection & validation, project folder structure standardization, full report content integration & format unification, Conclusion and References section writing, and course-compliant final submission preparation.

## 4. Environment Setup

```bash
pip install -r requirements.txt
```

## 5. Recommended Execution Order
Run from this folder (`Group Assignment - 525 Group`):

1. Data preprocessing
```bash
python memberA.py
```

2. Baseline model training (optional if using provided model files)
```bash
python memberB.py
```

3. Loss comparison experiment
```bash
python memberC.py
```

4. Hyperparameter sensitivity experiment
```bash
python memberD.py
```

5. Open and run notebook analysis
- Open `memberE.ipynb`
- The notebook uses:
  - `processed_data/`
  - `best_model_Huber.h5`

## 6. Included Pre-generated Outputs
To ensure reproducibility and quick review, this submission already includes:
- Processed datasets in `processed_data/`
- Trained model files (`best_model_*.h5`)
- Experiment result files and plots in `memberC_result/`, `memberD_result/`, and `memberE_result/`

## 7. Notes
- Full training runs (especially `memberC.py` and `memberD.py`) may take significant time depending on hardware.
- The scripts are organized to be run directly from the root folder of this project.
