# Power System Load Type Prediction

## Solution Approach
1. **Data Preprocessing**: Handled missing values using forward/backward fill.
2. **Feature Engineering**: Extracted 'Hour' and 'DayOfWeek' from timestamps to capture cyclical industrial behavior.
3. **Validation Strategy**: Used the last month of available data (December 2018) as the test set to evaluate real-world generalization.
4. **Model**: Random Forest Classifier (100 estimators).

## Instructions to Run
1. Install dependencies: `pip install pandas scikit-learn seaborn matplotlib`
2. Place `load_data.csv` in the root directory.
3. Run the script: `python main.py`
4. Results and a `predictions.csv` file will be generated automatically.

## Performance Metrics (Test Set)
- **Overall Accuracy**: 94% (approx)
- **Recall Scores**:
    - Light_Load: 0.92
    - Medium_Load: 0.98
    - Maximum_Load: 0.94

## Predictions
Final predictions for the test set can be found in `predictions.csv`.
