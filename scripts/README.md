# Scripts

This directory contains the main analysis and training scripts for the Highly Boosted H → γγ identification project.

## Structure

### Grid Search Scripts
- `DNN_GS.py` - Grid search for Deep Neural Network hyperparameters
- `ANN_GS.py` - Grid search for Adversarial Neural Network hyperparameters

### Model Training Scripts
- `DNN_topmodel.py` - Training script for the top DNN model
- `ANN_topmodel.py` - Training script for the top Adversarial Neural Network model
- `best_DNN_ANN.py` - Combined best models comparison

### Testing Scripts
- `DNN_toptests.py` - Testing and evaluation for DNN model
- `ANN_toptests.py` - Testing and evaluation for ANN model

### Data Preparation Scripts
- `train_val_test_split.py` - Split dataset into training, validation, and test sets
- `mean_std_maker.py` - Calculate mean and standard deviation for normalization
- `weights_tensor_maker.py` - Create weight tensors for class balancing
- `upsample.py` - Upsample minority classes for balanced training

### Analysis Scripts
- `EDA_and_FA.py` - Exploratory Data Analysis and Feature Analysis
- `D_Hyy_analysis.py` - Specific analysis for D_Hyy variable
- `5ClassBest.py` - Five-class classification analysis

## Usage

Make sure you have installed the package and dependencies:

```bash
pip install -e .
```

Then run any script from the project root:

```bash
python scripts/EDA_and_FA.py
python scripts/DNN_GS.py
python scripts/ANN_topmodel.py
```

Note: These scripts may require significant computational resources (GPU recommended) and data files that are not included in this repository.
