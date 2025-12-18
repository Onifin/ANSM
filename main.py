
from sklearn import manifold
from sklearn.decomposition import PCA

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from sklearn.utils import check_random_state
from mpl_toolkits.mplot3d import Axes3D
from sklearn.datasets import load_digits

digits = load_digits()
print(digits.images.shape)

X = digits.data
y = digits.target

# Método MDS
X_mds= manifold.MDS(n_components=2, n_init=4, init='random').fit_transform(X).T

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(1,1,1)
plt.scatter(X_mds[0], X_mds[1], c=y, cmap='tab10')
plt.title("MDS")
ax.xaxis.set_major_formatter(NullFormatter())
ax.yaxis.set_major_formatter(NullFormatter())
plt.axis('tight')
plt.ylabel('Y coordinate')
plt.xlabel('X coordinate')
plt.show()