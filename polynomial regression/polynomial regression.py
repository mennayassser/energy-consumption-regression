import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# load dataset
data = pd.read_csv('assignment1dataset.csv')
print(data.describe())

# measure correlation between features and energy consumption
correlation = data.corr()['Energy Consumption'].sort_values(ascending=False).drop('Energy Consumption')
print(correlation.sort_values(ascending=False))

# choose features with correlation above 0.1
selected_features = correlation[abs(correlation) > 0.1].index.tolist()
print("Selected features:", selected_features)

# if selected features are less than 3, select top 3 features based on absolute correlation
if len(selected_features) < 2:
    selected_features = correlation.abs().nlargest(3).index.tolist()

x = data[selected_features].values
y = data['Energy Consumption'].values

# check for missing values
print(data.isna().sum())

# split dataset to training and testing with ratio 80:20
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# normalize function 
def normalize(x_train, x_test):
    min_val = np.min(x_train, axis=0)
    max_val = np.max(x_train, axis=0)
    x_train_norm = (x_train - min_val) / (max_val - min_val)
    x_test_norm = (x_test - min_val) / (max_val - min_val)
    return x_train_norm, x_test_norm

# normalize x features only
x_train, x_test = normalize(x_train, x_test)

# function to generate polynomial features up to the given degree
def polynomial_features(x, degree):
    # there is always a column of 1s for the zero degree
    features = np.ones((x.shape[0], 1)) 

    for d in range(1, degree + 1):
        for i in range(x.shape[1]):
            features = np.hstack((features, (x[:, i:i+1] ** d)))

    return features


# calculate MSE for polynomial regression models with degrees from 1 to 10
degrees = range(1, 11)
train_mse_values = []
test_mse_values = []

for degree in degrees:
    X_train_poly = polynomial_features(x_train, degree)
    X_test_poly = polynomial_features(x_test, degree)

    model = LinearRegression(fit_intercept=False)
    model.fit(X_train_poly, y_train)

    y_train_pred = model.predict(X_train_poly)     
    train_mse = mean_squared_error(y_train, y_train_pred)
    train_mse_values.append(train_mse)


    y_test_pred = model.predict(X_test_poly)
    test_mse = mean_squared_error(y_test, y_test_pred)
    test_mse_values.append(test_mse)
    
    print(f"Degree: {degree}, Training MSE: {train_mse}, Testing MSE: {test_mse}")

best_train_degree = degrees[np.argmin(train_mse_values)]
best_test_degree = degrees[np.argmin(test_mse_values)]
print(f"Best Training MSE: {min(train_mse_values):.2f} at degree {best_train_degree}")
print(f"Best Testing MSE: {min(test_mse_values):.2f} at degree {best_test_degree}")

# draw plot of MSE vs degree for both training and testing
plt.figure(figsize=(10, 6))
plt.plot(degrees, train_mse_values, marker='o', color = 'blue', label='Training MSE')
plt.plot(degrees, test_mse_values, marker='o', color = 'red', label='Testing MSE')
plt.xlabel('degree')
plt.ylabel('Mean Squared Error')
plt.title('MSE vs Polynomial Degree')
plt.xticks(degrees)
plt.grid(True)
plt.legend()
plt.show()