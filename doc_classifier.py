# Enter your code here. Read input from STDIN. Print output to STDOUT
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer, TfidfTransformer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline

def get_file_content():
    y = []
    x = []
    
    with open("trainingdata.txt", 'r') as f:
        lines = f.readlines()
        
    line_nb = int(lines[0])
    
    for i in range(1, line_nb + 1):
        line = lines[i].strip()
        

        parts = line.split(' ', 1)
        
        y.append(int(parts[0]))
        x.append(parts[1].strip(' '))
            
    return x, y

def _get_data_test():
    return [elem.strip(' ') for elem in sys.stdin.read().strip().splitlines()[1:] if len(elem)]

def process_model(X_train, y_train, X_test):
    my_pipeline = Pipeline([
                    ('vect', CountVectorizer()),
                    ('tfidf', TfidfTransformer()),
                    ('mdl', MultinomialNB()),
    ])
    my_pipeline.fit(X_train, y_train)
    y_pred = my_pipeline.predict(X_test)
    return y_pred

def main():
    # 1. Get Training Data
    X_train, y_train = get_file_content()
    
    # 2. Get Test Data
    # Keep as a list of strings, do not convert to DataFrame yet
    X_test = _get_data_test()
    
    # 4. Train and Predict
    y_train = np.array(y_train)
    y_pred = process_model(X_train, y_train, X_test)
    # print(X_test_vec)
    
    # 5. Output
    for i in y_pred:
        print(i)
    
if __name__=='__main__':
    main()
