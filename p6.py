import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
X = np.linspace(0, 10, 100)
y = np.sin(X) + np.random.normal(0, 0.2, 100)

def lwr(x0, X, y, tau):
    Xb = np.c_[np.ones(len(X)), X]
    w = np.exp(-(X - x0)**2 / (2 * tau**2))
    W = np.diag(w)
    theta = np.linalg.inv(Xb.T @ W @ Xb) @ Xb.T @ W @ y
    return np.array([1, x0]) @ theta

tau = 0.5
y_pred = np.array([lwr(x, X, y, tau) for x in X])

plt.scatter(X, y, color='blue', s=10, label='Data')
plt.plot(X, y_pred, color='red', linewidth=2, label='LWR')
plt.xlabel("X")
plt.ylabel("y")
plt.title("Locally Weighted Regression")
plt.legend()
plt.grid(True)
plt.show()
