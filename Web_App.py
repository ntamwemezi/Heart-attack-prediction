import numpy as np
import pickle
import streamlit as st

# Load the trained model
loaded_model = pickle.load(open('D:/Machine Learning/Machine Learning_Work/Heart_Attack.sav', 'rb'))

# Prediction function
def Heart_Attack_Prediction(input_data):
    # Convert input to numeric array
    input_array = np.array(input_data, dtype=float).reshape(1, -1)
    predicted_status = loaded_model.predict(input_array)

    if predicted_status[0] == 1:
        return 'Heart Attack: Positive'
    else:
        return 'Heart Attack: Negative'

# Main Streamlit app
def main():
    st.title("❤️ Heart Attack Prediction App")
    st.write("Please enter the patient details below:")

    # Input fields
    Age = st.text_input('Age:')
    Sex = st.selectbox('Sex:', ['Male', 'Female'])
    ChestPain = st.text_input('Chest Pain Type:')
    RestBP = st.text_input('Resting Blood Pressure:')
    Chol = st.text_input('Cholesterol:')
    Fbs = st.text_input('Fasting Blood Sugar:')
    RestECG = st.text_input('Resting ECG:')
    MaxHR = st.text_input('Max Heart Rate:')
    ExAng = st.selectbox('Exercise Induced Angina:', ['Yes', 'No'])
    Oldpeak = st.text_input('Oldpeak:')
    Slope = st.slider('Slope of Peak Exercise ST Segment:', 0, 2, 1)
    Ca = st.text_input('Number of Major Vessels (0–3):')
    Thal = st.text_input('Thalassemia:')

    # Prediction button
    if st.button('Get Result'):
        # Convert categorical inputs to numeric if needed
        sex_val = 1 if Sex == 'Male' else 0
        exang_val = 1 if ExAng == 'Yes' else 0

        # Build input list
        input_data = [
            Age, sex_val, ChestPain, RestBP, Chol, Fbs,
            RestECG, MaxHR, exang_val, Oldpeak, Slope, Ca, Thal
        ]

        # Run prediction
        result = Heart_Attack_Prediction(input_data)
        st.success(result)

# Run the app
if __name__ == '__main__':
    main()