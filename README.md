# Iris Flower Classification 🌸

## Project Overview
This project is part of my CodeAlpha Data Science Internship. The objective is to classify Iris flowers into three species using Machine Learning.

## Dataset
The Iris dataset from Scikit-learn is used in this project.

- Total records: 150
- Features: 4
- Species: Setosa, Versicolor, Virginica
- Missing values: 0

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Steps
1. Loaded the Iris dataset.
2. Performed data exploration.
3. Checked missing values and statistical information.
4. Created data visualizations.
5. Split the dataset into training and testing sets.
6. Applied StandardScaler for feature scaling.
7. Trained a Logistic Regression model.
8. Evaluated the model using accuracy, classification report, and confusion matrix.

## Model Performance
- Algorithm: Logistic Regression
- Test size: 20%
- Accuracy: **93.33%**
- Correct predictions: 28 out of 30

## Visualizations
The following graphs are saved in the `output` folder:

- Species Distribution
- Petal Length vs Petal Width
- Feature Correlation Heatmap
- Confusion Matrix

## How to Run the Project

### 1. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Run the Python file
```bash
python iris_classification.py
```

## Project Structure
```text
CodeAlpha_Iris_Classification/
│
├── iris_classification.py
├── requirements.txt
├── README.md
└── output/
    ├── species_count.png
    ├── petal_scatter.png
    ├── correlation_heatmap.png
    └── confusion_matrix.png
```

## Conclusion
The Logistic Regression model successfully classified Iris flowers with 93.33% accuracy on the test dataset.

**Internship:** CodeAlpha Data Science Internship