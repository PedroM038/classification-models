# Classification Models

Comparative analysis of six classical classifiers — KNN, Naïve Bayes, LDA, Logistic Regression, Decision Tree, and SVM — evaluated on a dataset with 20,000 training and 58,646 test examples (132 features, 10 classes).

## Experiments

- Accuracy vs. training set size (1k–20k in 1k increments)
- Performance with small data (100, 200, 500, 1000 examples)
- Prediction time on the full test set
- Hyperparameter sensitivity analysis
- Confusion matrices and error overlap (IoU) between classifiers

## Usage

```bash
python main.py
```

Results (plots) are saved to the `results/` directory.

## Project Structure

```
main.py          # Main experiment script
data/            # Dataset files (train/test)
results/         # Generated plots
main.pdf         # Final report in PDF format
```

## Requirements

- Python 3
- numpy, matplotlib, seaborn, scikit-learn
