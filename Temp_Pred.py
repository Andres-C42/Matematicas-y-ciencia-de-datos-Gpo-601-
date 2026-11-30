import numpy as np
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression


st.write(''' # Predicción de la temperatura en ciudades de México ''')
st.image("Temperatura.jpg", caption="Temperatura promedio esperada en Acapulco, Acuña y Aguascalientes.")

st.header('Datos de evaluación')

def user_input_features():
  City = st.number_input('Ciudad (Acapulco = 0, Acuña = 1, Aguascalientes = 2):', min_value=0, max_value=2, value=1, step=1)
  month = st.number_input('Mes:', min_value=0, max_value=12, value=1, step=1)
  year = st.number_input('Año:', min_value=1800, max_value=2100, value=2000, step=1)

  user_input_data = {'year': year,
                     'month': month,
                     'month2': month ** 2,
                     'City': City}

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

temperaturas = pd.read_csv('Temperaturas_Mexico.csv')
X = temperaturas[['year', 'month', 'month2', 'City']]
Y = temperaturas['AverageTemperature']

modelo = LinearRegression()
modelo.fit(X, Y)

prediction = modelo.predict(df)

st.subheader('Predicción')
st.write(f'Temperatura promedio esperada: {prediction[0]:.1f} °C')
