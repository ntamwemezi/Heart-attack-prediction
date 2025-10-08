# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import numpy as np
import pickle

loaded_model=pickle.load(open('D:/Machine Learning/Machine Learning_Work/Heart_Attack.sav','rb'))

input_data = [[40, 1, 1, 129, 203, 1, 2,150, 0, 2.3, 3, 0.0, 0]] ### new prediction using new data


predicted_status = loaded_model.predict(input_data)
print(f"Heart status: {predicted_status[0]:} ")

if predicted_status == 1:
    print('Heart Attack: Positive')
else:
    print('Heart Attack: Negative')