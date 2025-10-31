Project Title: Machine Learning–Based SMS Spam Filtering
Author: Preethi Reddy Boosi
Course: CS 7600 – Trust Networks

-----------------------------------------------------
1. OVERVIEW
-----------------------------------------------------
This project focuses on detecting spam messages using supervised learning.
It reads an SMS dataset (each line has a message and its label),
extracts four key numeric features, generates both CSV and ARFF files,
and evaluates five different classifiers using 10-fold cross-validation.

-----------------------------------------------------
2. HOW TO EXECUTE
-----------------------------------------------------
From the main project directory, run the following command in PowerShell or Terminal:

python src\extract_and_train.py --input "english_big.txt" --save_to artifacts

This will automatically create an “artifacts” folder and store all output files inside it.

-----------------------------------------------------
3. GENERATED OUTPUTS
-----------------------------------------------------
After running successfully, you will find:
- sms_features.csv → feature dataset in CSV format
- sms_features.arff → file to be opened in WEKA for analysis
- results.csv → table of Accuracy, TPR (True Positive Rate), FPR (False Positive Rate)
- metrics_summary.txt → readable performance summary showing the best model

-----------------------------------------------------
4. FEATURES USED
-----------------------------------------------------
1. Total character count in each message
2. Number of currency symbols (e.g., $, £, €, ₹)
3. Number of numeric strings (such as phone numbers or codes)
4. Frequency of the most common token across the dataset

These features capture the structure and content patterns that often appear in spam texts.

-----------------------------------------------------
5. MODELS AND EVALUATION
-----------------------------------------------------
The program evaluates five classifiers:
• Decision Tree (CART / J48-style)
• Multinomial Naive Bayes
• K-Nearest Neighbors (k=5)
• Support Vector Machine (RBF Kernel)
• Random Forest (200 trees)

The evaluation is done using stratified 10-fold cross-validation,
and the metrics reported are Accuracy, TPR (for spam), and FPR (for spam).

-----------------------------------------------------
6. DATASET INFORMATION
-----------------------------------------------------
Dataset: SMS Spam Corpus v0.1 Big  
File: english_big.txt  
Total messages: 1324  
Ham messages: 1002  
Spam messages: 322  
The dataset was used exactly as provided, without modification.


