import pandas as pd 
df = pd.read_csv("IoTDIAD_sum.csv")
print( df['Label'].value_counts())
