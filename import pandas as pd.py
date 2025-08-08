import pandas as pd
import sklearn.linear_model as lm

dataset=pd.read_csv("height_weight_data.csv")

x=dataset[["height"]]       
y=dataset[["weight"]] 


model=lm.LinearRegression()
model.fit(x,y)                 

print(model.predict([[160]]))
