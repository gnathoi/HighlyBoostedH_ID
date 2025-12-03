# Identification of highly boosted H → γγ decays with the ATLAS detector using deep neural networks

[![CI/CD](https://github.com/gnathoi/HighlyBoostedH_ID/workflows/CI%2FCD/badge.svg)](https://github.com/gnathoi/HighlyBoostedH_ID/actions)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## Overview

This thesis presents the development and implementation of two innovative jet tagging algorithms designed for the identification of highly boosted H → γγ decays using the ATLAS detector at the Large Hadron Collider (LHC). These algorithms leverage two neural network architectures to enhance the identification process. The code for this work is contained in this repository.

This work required significant compute resources (Nvidia A100) and time (approx. 1 week per NN). 

## Algorithms

### Deep Neural Network (DNN) Jet Tagger

- **Performance**: Comparable to existing algorithms designed for highly boosted Z → e+e− decays.
- **Features**:
  - Multifunctional, effective in also identifying Z → e+e− decays.
  - High classification rates, comparable to [another DNN jet tagging algorithm](https://cds.cern.ch/record/2845238) for highly boosted heavy bosons

### Adversarial Neural Network (ANN) Jet Tagger

- **Architecture**: Utilizes an Adversarial Neural Network for mass-decorrelated classification.
- **Noteable results**:
  - Very slight performance decrease compared to DNN-based tagger.
  - Also functional as a dual-use jet tagger.
  - Achieves a 27.8% reduction in mutual information between the mass feature and scalar discriminant metric.
  - Demonstrates enhanced rejection rates for background (τ)τ-jets.

## Read the thesis on the [CERN document server.](https://cds.cern.ch/record/2878576?ln=en)

```bibtex
@thesis{Hey:2878576,
      author        = "Hey, Nathaniel",
      title         = "{Identification of highly boosted H → γγ decays with
                       the ATLAS detector using deep neural networks}",
      school        = "University of Edinburgh",
      year          = "2023",
      url           = "https://cds.cern.ch/record/2878576",
      note          = "Presented 29 Sep 2023",
}
```

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for training)
- Git

### Setup

1. Clone the repository:
```bash
git clone https://github.com/gnathoi/HighlyBoostedH_ID.git
cd HighlyBoostedH_ID
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install the package and dependencies:
```bash
pip install -e .
```

4. For development (includes linting tools):
```bash
pip install -e ".[dev]"
```

### Setting up Pre-commit Hooks

To ensure code quality, install pre-commit hooks:

```bash
pre-commit install
```

This will automatically run code formatters and linters before each commit.

## Project Structure

```
HighlyBoostedH_ID/
├── scripts/              # Main analysis and training scripts
│   ├── DNN_GS.py        # DNN grid search
│   ├── ANN_GS.py        # ANN grid search
│   ├── DNN_topmodel.py  # DNN training
│   ├── ANN_topmodel.py  # ANN training
│   └── ...
├── utils/               # Reusable utility modules
│   ├── data.py         # Data loading and processing
│   ├── networks.py     # Neural network architectures
│   ├── train.py        # Training utilities
│   ├── testing.py      # Testing utilities
│   └── ...
├── pyproject.toml      # Project configuration and dependencies
├── .pre-commit-config.yaml  # Pre-commit hooks configuration
└── README.md
```

## Usage

### Running Analysis Scripts

All scripts should be run from the project root directory:

```bash
# Exploratory Data Analysis
python scripts/EDA_and_FA.py

# Grid Search for DNN
python scripts/DNN_GS.py

# Train the top ANN model
python scripts/ANN_topmodel.py

# Run tests on trained models
python scripts/DNN_toptests.py
```

See [scripts/README.md](scripts/README.md) for detailed descriptions of each script.

### Code Quality

This project uses several tools to maintain code quality:

- **Black**: Code formatting
- **isort**: Import sorting
- **flake8**: Linting
- **mypy**: Type checking

To manually run these tools:

```bash
# Format code
black .

# Sort imports
isort .

# Lint code
flake8 .

# Type check
mypy utils/
```

Or run all pre-commit hooks:

```bash
pre-commit run --all-files
```

## Development

### Running Tests

```bash
pytest --cov=utils
```

### CI/CD

This project uses GitHub Actions for continuous integration. On every push and pull request, the following checks are run:

- Code formatting (Black)
- Import sorting (isort)
- Linting (flake8)
- Type checking (mypy)
- Pre-commit hooks
- Unit tests (pytest)

## Requirements

- PyTorch >= 1.9.0
- NumPy >= 1.21.0
- Pandas >= 1.3.0
- SciPy >= 1.7.0
- scikit-learn >= 0.24.0
- Matplotlib >= 3.4.0
- Seaborn >= 0.11.0
- tqdm >= 4.62.0

See [pyproject.toml](pyproject.toml) for the complete list of dependencies.

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run pre-commit hooks (`pre-commit run --all-files`)
5. Commit your changes (`git commit -m 'Add some amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

