# ML Traffic Volume Prediction

A machine learning project that predicts traffic volume using various regression models.

## Overview

This project analyzes traffic volume data and builds predictive models using different machine learning algorithms. It compares the performance of Linear Regression, Decision Tree, and Random Forest models to predict traffic volume based on temporal and weather features.

## Features

- **Data preprocessing**: Removes duplicates and extracts temporal features (day, month, year, hour)
- **Feature engineering**: Converts categorical variables using one-hot encoding
- **Multiple models**: Trains and compares three regression models:
  - Linear Regression
  - Decision Tree Regressor
  - Random Forest Regressor
- **Model evaluation**: Computes R² score and Mean Squared Error (MSE) for both training and test sets
- **Model persistence**: Saves trained models to disk using joblib
- **Visualization**: Generates distribution plots of traffic volume

## Requirements

- Python 3.x
- pandas
- matplotlib
- seaborn
- scikit-learn
- joblib

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ml-predict-traffic-volume
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On macOS/Linux
# or
.venv\Scripts\activate  # On Windows
```

3. Install dependencies:
```bash
pip install pandas matplotlib seaborn scikit-learn joblib
```

## Usage

1. Ensure your data file `data.csv` is in the project root directory

2. Run the main script:
```bash
python main.py
```

3. Results will be saved in the `output/` directory:
   - Traffic volume distribution plot
   - Trained model files (`.pkl`)

## Project Structure

```
ml-predict-traffic-volume/
├── data.csv              # Input dataset
├── main.py               # Main training script
├── output/               # Generated outputs (models, plots)
├── .gitignore
└── README.md
```

## Model Performance

The script evaluates each model using:
- **R² Score**: Measures how well the model explains variance in traffic volume
- **Mean Squared Error (MSE)**: Measures average squared difference between predictions and actual values

Results are computed for both training and test sets to detect overfitting.

## Output

- **Distribution plot**: `output/Distribution of Traffic Volume.jpg`
- **Saved models**: `output/Linear Regression.pkl`, `output/Decision Tree.pkl`, `output/Random Forest.pkl`
- **Console output**: Model performance metrics and sample predictions

## License

This project is open source and available under the MIT License.
