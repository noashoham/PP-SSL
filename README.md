## Prediction-Powered Semi-Supervised Learning with Online Power Tuning

This repository contains the code used in the paper:  
**"Prediction-Powered Semi-Supervised Learning with Online Power Tuning"**

The repository provides implementations of synthetic and real-data experiments as presented in the paper.

---

## 📁 Contents

### 🔬 Experiments

- `exp_2_groups.py`  
  Reproduces results for the **synthetic experiment without group indicators**.

- `exp_2_groups_feature.py`  
  Reproduces results for the **synthetic experiment with group indicators**.

- `exp_california_housing.py`  
  Reproduces results for the **tabular regression experiment** using the **California Housing dataset**.

- `exp_age_estimation.py`  
  Reproduces results for the **visual regression experiment** using the **UTKFace age estimation dataset**.

### ⚙️ Utilities and Helpers

- `utils.py`  
  General utility functions for all experiments.

- `create_dataset.py`  
  Data loading and splitting utilities for the tabular dataset.

- `custom_dataset_dataloader.py`  
  Data preparation and dataloaders for the UTKFace visual dataset.

- `lambda_opt.py`  
  Computes theoretical $\lambda$ for the PPI++ method.

- `functions.py`, `inference.py`  
  Training and evaluation utilities for visual experiments.

- `mlp_models.py`  
  MLP model definitions for the synthetic experiment.

- `linear_reg_models.py`  
  Linear model definitions for the tabular experiment.

- `model.py`  
  ResNet50 model definition for the visual experiment.

- `train_eval.py`  
  Training and evaluation logic for synthetic and tabular experiments.

---

## 🧰 Prerequisites

Ensure the following Python packages are installed in your environment:

- numpy  
- torch  
- tqdm  
- pandas  
- matplotlib  
- scikit-learn  
- seaborn  
- scipy

---

## 🚀 Running the Experiments

To run an experiment, simply execute the corresponding script with Python:

```bash
python <script_name>.py

