from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    pclass = int(request.form['pclass'])
    sex = request.form['sex']
    age = float(request.form['age'])
    fare = float(request.form['fare'])
    embarked = request.form['embarked']

    le_sex = pickle.load(open('le_sex.pkl', 'rb'))
    le_embarked = pickle.load(open('le_embarked.pkl', 'rb'))

    sex_encoded = le_sex.transform([sex])[0]
    embarked_encoded = le_embarked.transform([embarked])[0]

    prediction = model.predict([[pclass, sex_encoded, age, fare, embarked_encoded]])
    result = "Survived" if prediction[0] == 1 else "Not Survived"

    return render_template('result.html', result=result)

if __name__ == "__main__":
    app.run(debug=True)
