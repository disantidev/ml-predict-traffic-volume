import os
import shutil
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib as jl
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

try:
    shutil.rmtree(os.path.join("output"))
    os.makedirs(os.path.join("output"))
except OSError as e:
    print(f"Error: {e.strerror}")

df = pd.read_csv("data.csv")
df = df.drop_duplicates()

plt.figure(figsize=(10,6))
sns.histplot(df['traffic_volume'], kde=True)
plt.title('Distribution of Traffic Volume')
plt.savefig(os.path.join("output/Distribution of Traffic Volume.jpg"))

df['date_time'] = pd.to_datetime(df['date_time'], format="mixed")
df['day'] = df['date_time'].dt.day_name()
df['month'] = df['date_time'].dt.month
df['year'] = df['date_time'].dt.year
df['hour'] = df['date_time'].dt.hour
df.drop('date_time', axis=1, inplace=True)

df = pd.get_dummies(df, columns=list(set(df.columns) - set(df._get_numeric_data().columns)))

x = df.drop('traffic_volume', axis=1)
y = df['traffic_volume']

x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.85, shuffle=True, random_state=42)

models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(),
    'Random Forest' : RandomForestRegressor()
}

for model in models.values():
    model.fit(x_train, y_train)

data = {}
model_list = []
train_r2_score = []
test_r2_score = []
train_mean_squared_error = []
test_mean_squared_error = []

for model_name, model in models.items():
    pred_train = model.predict(x_train)
    pred_test = model.predict(x_test)
    model_list.append(model_name)
    train_r2_score.append(r2_score(y_train,pred_train))
    test_r2_score.append(r2_score(y_test,pred_test))
    train_mean_squared_error.append(mean_squared_error(y_train,pred_train))
    test_mean_squared_error.append(mean_squared_error(y_test,pred_test))

data['model'] = model_list
data['train_r2_score'] = train_r2_score
data['test_r2_score'] = test_r2_score
data['train_mean_squared_error'] = train_mean_squared_error
data['test_mean_squared_error'] = test_mean_squared_error
data = pd.DataFrame(data)

sns.barplot(y='model', x='test_r2_score', data=data, orient='h')

for model_name, model in models.items():
	file_path = os.path.join("output/", f"{model_name}.pkl")
	jl.dump(model, file_path)
	print(f"{model_name} model saved to {file_path}")

loaded_models = []

for i in range(3):
    loaded_models.append(jl.load("output/" + model_list[i] + ".pkl"))
    print(f"Model {model_list[i]} loaded successfully.")

sample_data = x_test.iloc[:10]
y_test = y_test.iloc[:10]

for model_name, model in zip(model_list, loaded_models):
    prediction = model.predict(sample_data)
    mse = mean_squared_error(y_test, prediction)
    print(f"{model_name} MSE: {mse}")
