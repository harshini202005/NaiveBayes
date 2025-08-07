import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('train.csv')  

features = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked']
target = 'Survived'

df = df[features + [target]]

df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)


le_sex = LabelEncoder()
le_embarked = LabelEncoder()

df['Sex'] = le_sex.fit_transform(df['Sex'])
df['Embarked'] = le_embarked.fit_transform(df['Embarked'])


X = df[features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = GaussianNB()
model.fit(X_train, y_train)


pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(le_sex, open('le_sex.pkl', 'wb'))
pickle.dump(le_embarked, open('le_embarked.pkl', 'wb'))

print("Model and encoders saved successfully.")
