Week 2 – Supervised Machine Learning Project

📌 Project Overview

This project focuses on implementing Supervised Machine Learning techniques using Python. It includes two real-world machine learning applications: Titanic Survival Prediction (Classification) and House Price Prediction (Regression). The main objective is to understand how machine learning algorithms work, train predictive models using real-world datasets, evaluate their performance, and generate accurate predictions. The project uses algorithms such as Linear Regression, Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbors (KNN). It also includes data preprocessing, feature engineering, model comparison, hyperparameter tuning, performance evaluation, and data visualization.

🎯 Project Objectives

- Understand the fundamentals of Supervised Machine Learning.
- Implement classification and regression algorithms.
- Predict Titanic passenger survival.
- Predict house prices using housing data.
- Compare different machine learning models.
- Evaluate models using appropriate performance metrics.
- Visualize results using graphs and charts.

🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook
- Joblib

📂 Project Structure

week2_ml_project/
│
├── data/
│   ├── titanic.csv
│   └── house_prices.csv
│
├── notebooks/
│   └── week2_supervised_learning.ipynb
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── titanic_classification.py
│   ├── house_price_regression.py
│   └── generate_notebook.py
│
├── outputs/
│   ├── models/
│   ├── plots/
│   └── reports/
│
├── main.py
├── predict.py
├── requirements.txt
└── README.md

🚢 Project 1: Titanic Survival Prediction

This project uses the Titanic dataset to predict whether a passenger survived or did not survive the Titanic disaster.

Machine Learning Type: Classification

Algorithms Used:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)

Evaluation Metrics:

- Accuracy Score
- Confusion Matrix
- F1 Score
- ROC-AUC Score

🏠 Project 2: House Price Prediction

This project uses housing data to predict house sale prices based on different property features, such as living area, overall quality, garage capacity, and construction year.

Machine Learning Type: Regression

Algorithms Used:

- Linear Regression
- Multiple Linear Regression
- Random Forest Regression

Evaluation Metrics:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R² Score

📊 Data Visualization

The project generates different visualizations to understand and evaluate model performance.

- Model Comparison Charts
- Confusion Matrices
- ROC Curves
- Feature Importance Graphs
- Actual vs Predicted Price Graphs
- Residual Plots
- Decision Tree Hyperparameter Tuning Graphs

All generated graphs and reports are available in the "outputs/" directory.

⚙️ Installation and Execution

Step 1: Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

Step 2: Open the project folder

cd week2_ml_project

Step 3: Install the required libraries

pip install -r requirements.txt

Step 4: Run the complete project

python main.py

Step 5: Run prediction

python predict.py

The prediction script provides an interactive menu to perform house price and Titanic survival predictions.

📈 Expected Results

After executing the project, the system generates:

- Trained machine learning models.
- Classification and regression evaluation reports.
- Model comparison results.
- Data visualization graphs.
- Prediction results for both datasets.

📚 Learning Outcomes

Through this project, I gained practical knowledge of:

- Supervised Machine Learning.
- Classification and Regression.
- Data Cleaning and Preprocessing.
- Feature Engineering.
- Model Training and Testing.
- Model Evaluation and Comparison.
- Hyperparameter Tuning.
- Data Visualization.
- Making predictions using trained models.

👨‍💻 Author

GokulNathan 

Machine Learning Project – Week 2

⭐ Conclusion

This project demonstrates the practical implementation of Supervised Machine Learning through two real-world applications. By combining classification and regression techniques, it provides a better understanding of machine learning workflows, model evaluation, and prediction. It serves as a foundation for learning and developing more advanced machine learning projects.
