import pandas as pd #alias pd ,pandas to read dataset
import matplotlib.pyplot as plot
import sklearn.linear_model as lm

mydata=pd.read_csv("data_height.csv") #mydata ilott data_height.csv file kodukkan

x=mydata[["height"]]       #csv ile height table values x ilott
y=mydata[["weight"]]       #csv ile weight table values y ilott

plot.scatter(x,y)     #plot graph points
plot.show()

model=lm.LinearRegression()
model.fit(x,y)                 #creating model y=mx+c

print(model.predict([[160]]))
print(mydata)