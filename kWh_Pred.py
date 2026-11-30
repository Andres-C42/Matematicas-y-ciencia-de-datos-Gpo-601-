import numpy as np
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression


st.write(''' # Predicción de la eficiencia energética ''')
st.image("WindTurbine.jpg", caption="Eficiencia energética esperada de una turbina electrica.")

st.header('Datos de evaluación')

def user_input_features():
  Velocidad_Viento_ms = st.number_input('Velocidad del Viento en m/s:', min_value=1, max_value=30, value=1, step=1)
  Temperatura_Ambiente_C = st.number_input('Temperatura Ambiente en °C:', min_value=-10, max_value=50, value=1, step=1)
  Presion_Atmosferica_hPa = st.number_input('Presion Atmosferica en hPa:', min_value=950, max_value=1050, value=950, step=1)

  user_input_data = {'Velocidad_Viento_ms': Velocidad_Viento_ms,
                     'Temperatura_Ambiente_C': Temperatura_Ambiente_C,
                     'Presion_Atmosferica_hPa': Presion_Atmosferica_hPa}

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

temperaturas = pd.read_csv('viento_limpio.csv')
X = temperaturas[['Velocidad_Viento_ms', 'Temperatura_Ambiente_C', 'Presion_Atmosferica_hPa']]
Y = temperaturas['Eficiencia_Energetica_kWh']

modelo = LinearRegression()
modelo.fit(X, Y)

prediction = modelo.predict(df)

st.subheader('Predicción')
st.write(f'Eficiencia energética esperada: {prediction[0]:.2f} kWh')