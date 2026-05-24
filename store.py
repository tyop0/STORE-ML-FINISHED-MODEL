#This is a stremalit code for A store prediction profit or loss model
import streamlit as st 
import pandas as pd 
import joblib
st.title('SUPER-STORE PROFIT/LOSS PREDICTION MODEL')
st.write('This is a model used to predict profit or loss of a store based on user input')
st.write('The dataset used to train the model was sourced from Kaggle.com')
st.link_button('Click the button to acces the dataset','https://www.kaggle.com/datasets/vivek468/superstore-dataset-final/data')
@st.cache_resource
def load():
  return joblib.load('model.joblib')

@st.cache_resource
def dummies():
  return joblib.load('dummies.joblib')

@st.cache_resource
def median():
  return joblib.load('median.joblib')

@st.cache_resource
def training():
  return joblib.load('features.joblib')

model = load()
training = training()
median = median()
dummies = dummies()
Sales = st.number_input('Sales in $',min_value=0,value=25)
Discount = st.number_input('Discount in $',min_value=0,value=25)

if st.button('PREDICT'):
  #adding new data to test the model
  new_data = pd.DataFrame([{
    'Sales':Sales,
    'Discount':Discount
  }])
  #converting columns that have values catg in nature more than 3
  knowmn_dummies = [col for col in dummies if col in new_data.columns]
  if knowmn_dummies:
    new_data = pd.get_dummies(new_data,columns=knowmn_dummies,drop_first=True)
    new_data = new_data.astype({col: int for col in new_data.select_dtypes(include='bool').columns})
  #replacing missing num values with median and those ctg that require *dummies* with the first value of the first row 
  for col in training:
    if col not in new_data.columns:
      if any(col.startswith(dc) for  dc in dummies):
        new_data[col] = 0
      else:
        new_data[col] = median[col]
  #assigning new data to clean versions 
  new_data = new_data[training]
  predict = model.predict(new_data)
  #displaying results 
  if predict[0] > 0:
    st.success(f'Profit: ${round(predict[0],2)}')
  else:
    st.warning(f'Loss: {predict[0]})')
