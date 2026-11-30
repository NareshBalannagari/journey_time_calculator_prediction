import tensorflow as tf 
import pandas as pd
import numpy as np
import pickle
import streamlit as st
from sklearn.preprocessing import StandardScaler,LabelEncoder
import datetime

model=tf.keras.models.load_model('model.h5')
with open('encoder.pkl','rb') as file:
    encoder=pickle.load(file)
with open('scaler.pkl','rb') as file:
    scaler=pickle.load(file)

st.title("travel time calculator")

pickup_datetime=st.text_input("pickup_datetime (YYYY-MM-DD HH:MM:SS)", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
dropoff_datetime=st.text_input("dropoff_datetime (YYYY-MM-DD HH:MM:SS)")
no_of_passengers=st.number_input("number of passengers", min_value=1, step=1)
pickup_longitude=st.number_input("pickup longitude")
pickup_latitude=st.number_input("pickup latitude")
dropoff_longitude=st.number_input("dropoff longitude")
dropoff_latitude=st.number_input("dropoff latitude")
store_and_fwd_flag=st.selectbox("store and fwd flag",['Y','N'])

input_data={
    'pickup_datetime':[pickup_datetime[11:13]],
    'dropoff_datetime':[dropoff_datetime[11:13]],
    'passenger_count':no_of_passengers,
    'pickup_longitude':[pickup_longitude],
    'pickup_latitude':[pickup_latitude],
    'dropoff_longitude':[dropoff_longitude],
    'dropoff_latitude':[dropoff_latitude],
    'store_and_fwd_flag':[encoder.transform([store_and_fwd_flag])[0]]
}
input_data=pd.DataFrame(input_data)
input_data['pickup_datetime']=pd.to_numeric(input_data['pickup_datetime'])
input_data['dropoff_datetime']=pd.to_numeric(input_data['dropoff_datetime'])
input_data_scaled=scaler.transform(input_data)

prediction=model.predict(input_data_scaled)
prediction_proba=prediction[0][0]
st.write(f"Predicted travel time: {prediction_proba/60} minutes")


