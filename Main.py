import matplotlib.pyplot as plt
from tkinter import *
from tkinter import filedialog
import tkinter as tk
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.feature_selection import RFE

# ---------------- WINDOW ----------------
root = Tk()
root.title("Travel Recommendation System")
root.geometry("1400x850")
root.configure(bg="#eef2f7")

# ---------------- GLOBALS ----------------
global filename, clf, rfe, X_train, X_test, y_train, y_test, fit

# ---------------- FUNCTIONS ----------------
def upload():
    global filename
    filename = filedialog.askopenfilename()
    pathlabel.config(text=filename)

    text.delete('1.0', END)
    with open(filename, "r") as file:
        for line in file:
            text.insert(END, line)

def featureSelection():
    global clf, rfe, fit, X_train, X_test, y_train, y_test

    dataset = pd.read_csv(filename)
    y = dataset['location']
    X = dataset.drop(['location'], axis=1)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1)

    clf = DecisionTreeClassifier()
    rfe = RFE(clf, n_features_to_select=3)
    fit = rfe.fit(X_train, y_train)

    text.delete('1.0', END)
    text.insert(END, "Feature Selection Completed\n\n")
    text.insert(END, f"Selected Features: {fit.support_}")

def decisionTree():
    clf.fit(rfe.transform(X_train), y_train)
    y_pred = clf.predict(rfe.transform(X_test))

    acc = metrics.accuracy_score(y_test, y_pred)

    text.delete('1.0', END)
    text.insert(END, "Decision Tree Rules:\n\n")
    text.insert(END, export_text(clf))
    text.insert(END, f"\n\nModel Accuracy: {acc*100:.2f}%")

def predict():
    testfile = filedialog.askopenfilename()
    test = pd.read_csv(testfile)

    result = clf.predict(rfe.transform(test))

    text.insert(END, "\n\nPrediction:\n")
    text.insert(END, str(result))

def graph():
    plt.figure()
    plt.bar(['Total Features', 'Selected Features'], [11, fit.n_features_])
    plt.title("Feature Selection Comparison")
    plt.show()

# ---------------- TITLE ----------------
title = Label(root,
              text="A STUDY ON PERSONALIZED TRAVEL ENTHUSIASTS RECOMMENDATIONS USING DECISION TREE MODELS",
              font=("Segoe UI", 20, "bold"),
              bg="#2c3e50",
              fg="white",
              pady=15)
title.pack(fill='x')

# ---------------- MAIN FRAME ----------------
main_frame = Frame(root, bg="#eef2f7")
main_frame.pack(fill='both', expand=True, padx=15, pady=15)

# LEFT PANEL (INPUTS)
left_frame = Frame(main_frame, bg="white", bd=2, relief="groove")
left_frame.pack(side="left", fill="both", expand=True, padx=(0,10))

# RIGHT PANEL (OUTPUT)
right_frame = Frame(main_frame, bg="white", bd=2, relief="groove")
right_frame.pack(side="right", fill="both", expand=True)

# ---------------- LEFT UI ----------------
Label(left_frame, text="Control Panel",
      font=("Segoe UI", 16, "bold"),
      bg="white", fg="#2c3e50").pack(pady=15)

btn_style = {
    "font": ("Segoe UI", 11, "bold"),
    "bg": "#3498db",
    "fg": "white",
    "width": 28,
    "height": 2,
    "bd": 0,
    "cursor": "hand2"
}

Button(left_frame, text="Upload Dataset", command=upload, **btn_style).pack(pady=10)

pathlabel = Label(left_frame, text="No file selected",
                  bg="#ecf0f1", fg="#2c3e50",
                  width=50, anchor='w', padx=10)
pathlabel.pack(pady=5)

Button(left_frame, text="Feature Selection", command=featureSelection, **btn_style).pack(pady=10)
Button(left_frame, text="Train Decision Tree", command=decisionTree, **btn_style).pack(pady=10)
Button(left_frame, text="Predict Location", command=predict, **btn_style).pack(pady=10)
Button(left_frame, text="Show Graph", command=graph, **btn_style).pack(pady=10)

# ---------------- RIGHT UI ----------------
Label(right_frame, text="Results & Output",
      font=("Segoe UI", 16, "bold"),
      bg="white", fg="#2c3e50").pack(pady=15)

text_frame = Frame(right_frame, bg="white")
text_frame.pack(fill='both', expand=True, padx=10, pady=10)

text = Text(text_frame,
            font=("Consolas", 11),
            bg="#f8f9fa",
            fg="#2c3e50",
            wrap="word",
            bd=1)
text.pack(side='left', fill='both', expand=True)

scroll = Scrollbar(text_frame, command=text.yview)
scroll.pack(side='right', fill='y')

text.config(yscrollcommand=scroll.set)

# ---------------- RUN ----------------
root.mainloop()