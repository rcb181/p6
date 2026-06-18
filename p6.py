import numpy as np
import matplotlib.pyplot as plt

X = np.linspace(0,10,100)
y = np.sin(X) + np.random.normal(0,0.2,100)
tau = 0.5
X1 = np.c_[np.ones(100), X]

yp = []
for x0 in X:
    w = np.exp(-(X-x0)**2/(2*tau**2))
    W = np.diag(w)
    t = np.linalg.pinv(X1.T@W@X1) @ X1.T @ W @ y
    yp.append([1,x0] @ t)

plt.scatter(X,y,s=10,color='blue')
plt.plot(X,yp,'r',color='red')
plt.title("LWR")
plt.xlabel("x")
plt.grid(True)
plt.legend()
plt.show()
