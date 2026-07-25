import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#load dataset
data = pd.read_csv('assignment1dataset.csv')
print(data.describe())

x1 = data['Square Footage'].values
x2 = data['Number of Occupants'].values
x3 = data['Appliances Used'].values
x4 = data['Average Temperature'].values
y = data['Energy Consumption'].values

#check for missing values
print(data.isna().sum())

def normalize(X):
    return (X - np.min(X)) / (np.max(X) - np.min(X))

#normalize the features
x1 = normalize(x1)
x2 = normalize(x2)
x3 = normalize(x3)
x4 = normalize(x4)

#calculated variable
x5 = data['Appliances Used'].values * data['Number of Occupants'].values
x5 = normalize(x5)

features = {
    'Square Footage': x1,
    'Number of Occupants': x2,
    'Appliances Used': x3,
    'Average Temperature': x4,
    'Appliances * Occupants': x5
}

#simple linear regression from scratch
def linear_regression(x, y, lr, epochs):
    n = len(y)
    m, c = 0.0, 0.0
    for _ in range(epochs):
        y_pred = m * x + c
        dm = (-2/n) * np.sum(x * (y - y_pred))
        dc = (-2/n) * np.sum(y - y_pred)
        m -= lr * dm
        c -= lr * dc
    mse = np.mean((y - y_pred) ** 2)
    return m, c, mse

#hyperparameters (value ranges for tuning)
learning_rate = [0.000001, 0.00001, .0001, 0.001, 0.01, 0.1]
epochs_list = [1, 2, 5, 8, 10, 20, 50, 100, 200, 500, 1000]
best_lr = 0
best_epochs = 0

best_parameters = {}

for feature_name, x in features.items():
    print(f"Tuning for feature: {feature_name}")
    best_lr = 0
    best_epochs = 0
    best_mse = float('inf')

    #lr tuning
    epochs = 2000  # default epochs for lr tuning
    for lr in learning_rate:
        m, c, mse = linear_regression(x, y, lr, epochs)
        print(f"LR: {lr}, Epochs: {epochs}, MSE: {mse}")
        if best_lr == 0 or mse < best_mse:
            best_lr = lr
            best_epochs = epochs
            best_mse = mse

    # epochs tuning
    lr = best_lr  # best lr from previous tuning
    for epochs in epochs_list:
        m, c, mse = linear_regression(x, y, lr, epochs)
        print(f"LR: {lr}, Epochs: {epochs}, MSE: {mse}")
        if mse < best_mse:
            best_epochs = epochs
            best_mse = mse

    best_parameters[feature_name] = {
        'learning_rate': best_lr,
        'epochs': best_epochs,
        'mse': best_mse
    }

print("\nBest Hyperparameters for Each Feature:")
for feature_name, params in best_parameters.items():
    print(f"{feature_name}: Learning Rate = {params['learning_rate']}, Epochs = {params['epochs']}, MSE = {params['mse']}")

#store results for plotting
lr_mse_results = {name : [] for name in features.keys()}
epochs_mse_results = {name : [] for name in features.keys()}

for feature_name, x in features.items():
    for lr in learning_rate:
        _, _, mse = linear_regression(x, y, lr, 2000)
        lr_mse_results[feature_name].append(mse)

    for epochs in epochs_list:
        _, _, mse = linear_regression(x, y, best_parameters[feature_name]['learning_rate'], epochs)
        epochs_mse_results[feature_name].append(mse)

#Simple Linear Regression Models
print ("\nSimple Linear Regression Models:")

simple_results = {}
for feature_name, x in features.items():
    lr = best_parameters[feature_name]['learning_rate']
    epochs = best_parameters[feature_name]['epochs']
    m, c, mse = linear_regression(x, y, lr, epochs)
    simple_results[feature_name] = {
        'm': m,
        'c': c,
        'mse': mse
    }
    print(f"{feature_name}: MSE = {mse}, m = {m}, c = {c}")

#multiple linear regression
def multiple_linear_regression(x, y, lr, epochs):
    n = len(y)
    m = np.zeros(x.shape[1])
    c = 0.0
    for _ in range(epochs):
        y_pred = np.dot(x, m) + c
        dm = (-2/n) * np.dot(x.T, (y - y_pred))
        dc = (-2/n) * np.sum(y - y_pred)
        m -= lr * dm
        c -= lr * dc
    mse = np.mean((y - y_pred) ** 2)
    return m, c, mse

#combining features for multiple linear regression
x_multiple_1 = np.column_stack([
    features["Square Footage"],
    features["Number of Occupants"]
])
x_multiple_2 = np.column_stack([
    features["Square Footage"],
    features["Appliances Used"]
])
x_multiple_3 = np.column_stack([
    features["Number of Occupants"],
    features["Average Temperature"]
])
x_multiple_4 = np.column_stack([
    features["Square Footage"],
    features["Number of Occupants"],
    features["Appliances Used"]
])


multiple_features = {
    "Square Footage & Number of Occupants": x_multiple_1,
    "Square Footage & Appliances Used": x_multiple_2,
    "Occupants & Temperature": x_multiple_3,
    "Square Footage, Occupants & Appliances": x_multiple_4
}

#tuning hyperparameters for multiple linear regression
best_parameters_multiple = {}

for feature_name, x in multiple_features.items():
    print(f"Tuning for feature combination: {feature_name}")
    best_lr = 0
    best_epochs = 0
    best_mse = float('inf')

    #lr tuning
    epochs = 2000  # default epochs for lr tuning
    for lr in learning_rate:
        m, c, mse = multiple_linear_regression(x, y, lr, epochs)
        print(f"LR: {lr}, Epochs: {epochs}, MSE: {mse}")
        if best_lr == 0 or mse < best_mse:
            best_lr = lr
            best_epochs = epochs
            best_mse = mse

    # epochs tuning
    lr = best_lr  # best lr from previous tuning
    for epochs in epochs_list:
        m, c, mse = multiple_linear_regression(x, y, lr, epochs)
        print(f"LR: {lr}, Epochs: {epochs}, MSE: {mse}")
        if mse < best_mse:
            best_epochs = epochs
            best_mse = mse

    best_parameters_multiple[feature_name] = {
        'learning_rate': best_lr,
        'epochs': best_epochs,
        'mse': best_mse
    }

print("\nBest Hyperparameters for Each Feature Combination:")
for feature_name, params in best_parameters_multiple.items():
    print(f"{feature_name}: Learning Rate = {params['learning_rate']}, Epochs = {params['epochs']}, MSE = {params['mse']}")

# store results for plotting
multiple_lr_mse_results = {name : [] for name in multiple_features.keys()}
multiple_epochs_mse_results = {name : [] for name in multiple_features.keys()}

for feature_name, x in multiple_features.items():
    for lr in learning_rate:
        _, _, mse = multiple_linear_regression(x, y, lr, 2000)
        multiple_lr_mse_results[feature_name].append(mse)

    for epochs in epochs_list:
        _, _, mse = multiple_linear_regression(x, y, best_parameters_multiple[feature_name]['learning_rate'], epochs)
        multiple_epochs_mse_results[feature_name].append(mse)

#plotting results
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

all_lr_mse = {**lr_mse_results, **multiple_lr_mse_results}
all_epochs_mse = {**epochs_mse_results, **multiple_epochs_mse_results}

# Learning Rate vs MSE
for feature_name, mse_values in all_lr_mse.items():
    axes[0].plot(learning_rate, mse_values, marker='o', label=feature_name)
axes[0].set_xscale('log')
axes[0].set_xlabel('Learning Rate')
axes[0].set_ylabel('MSE')
axes[0].set_title('Learning Rate vs MSE')
axes[0].legend(fontsize = 10)

for feature_name, mse_values in all_epochs_mse.items():
    axes[1].plot(epochs_list, mse_values, marker='o', label=feature_name)
axes[1].set_xlabel('Epochs')
axes[1].set_ylabel('MSE')
axes[1].set_title('Epochs vs MSE')
axes[1].legend(fontsize = 10)

plt.tight_layout()
plt.suptitle('Hyperparameter Tuning Results - All Models', fontsize=16)
plt.subplots_adjust(top=0.88)
plt.show()