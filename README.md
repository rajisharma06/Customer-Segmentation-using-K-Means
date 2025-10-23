# Customer-Segmentation-using-K-Means

Customer segmentation using **K-Means Clustering** to group customers based on purchasing behavior.

## Overview
This project applies **K-Means** on a sample dataset to identify distinct customer segments.
It demonstrates the use of clustering for marketing and business analytics.

## Features
- Loads customer data from CSV
- Performs preprocessing and feature scaling
- Uses **K-Means** to cluster customers
- Visualizes clusters with **Matplotlib**
- Saves trained model to `models/kmeans_model.pkl`

## Files
- `main.py` — runs the full process
- `data/customers.csv` — sample data
- `requirements.txt` — dependencies
- `README.md`, `.gitignore`, `LICENSE`

## Quick Start
```bash
pip install -r requirements.txt
python main.py
```

## Libraries
- pandas
- numpy
- matplotlib
- scikit-learn
- joblib
