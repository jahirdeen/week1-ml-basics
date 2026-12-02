# Week 1: Machine Learning Basics

A small, reproducible exercise based on the supplied Week 1 practice sheet. It demonstrates loading a CSV with pandas, splitting data into training and test sets, fitting a linear regression model, evaluating it, and predicting a house price from area.

## Requirements

- Python 3.10 or newer
- pip

## Run

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python predict_price.py
python predict_price.py --area 1800
```

The sample dataset is included at `data/house_prices.csv`. It is synthetic and exists only for demonstrating the workflow; it is not real market data and the predictions should not be used for decisions.

## Project files

- `predict_price.py` — data loading, train/test split, model, evaluation, and area-based prediction
- `data/house_prices.csv` — small synthetic example dataset
- `docs/` — supplied Week 1 overview and practice sheet

## Learning outcomes

- Recognize a supervised learning problem with a numeric target
- Use a reproducible train/test split
- Fit and evaluate a linear regression model
- Make a prediction from a user-provided area

## Source material

The overview and practice question PDFs in `docs/` were provided with the project materials. The AI and ML reference-note PDFs were not included in this repository. Add them only if you have permission to redistribute them.
