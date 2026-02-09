import pandas as pd
from ShervinKhLib import load_var,load_model
import warnings
warnings.filterwarnings("ignore")


new_data = [19,'Male' , 'Cleveland','non-anginal',110,230,False,'normal',150,False,0.8,'upsloping',0.0,'normal']


tree_best_t = load_var('./data/best_t')
model = load_model('./data/main_model.pkl')



columns = ['age', 'sex', 'dataset', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
       'thalch', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

new_x_df = pd.DataFrame([new_data], columns=columns)


predict_prop = model.predict_proba(new_x_df)[:,1]
y_pred = (predict_prop >= tree_best_t).astype(int)

pos = "High risk of heart disease detected"
neg = "Low risk of heart disease"


print(pos if y_pred == 1 else neg)