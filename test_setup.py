import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Create dummy data
np.random.seed(42)
X = np.random.rand(100, 1) * 10  # 100 random numbers
y = 2.5 * X + np.random.randn(100, 1) * 2  # Linear relationship with noise

# 2. Fit a quick model
model = LinearRegression()
model.fit(X, y)
prediction = model.predict([[5]])

# 3. Print results and Plot
print(f"✅ Libraries loaded successfully!")
print(f"✅ Model Prediction for X=5: {prediction[0][0]:.2f} (Expected ~12.5)")

sns.set_theme(style="darkgrid")
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', label='Regression Line')
plt.title("UV Environment Test: Regression Model")
plt.legend()
plt.show()