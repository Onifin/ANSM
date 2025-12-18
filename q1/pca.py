from sklearn.decomposition import PCA

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from sklearn.datasets import load_digits
import os

digits = load_digits()
print(digits.images.shape)

X = digits.data
y = digits.target

# Método PCA
X_pca= PCA(n_components=2).fit_transform(X).T

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(1,1,1)
plt.scatter(X_pca[0], X_pca[1], c=y, cmap='tab10')
plt.colorbar(label='Digit Label')
plt.title("PCA")
ax.xaxis.set_major_formatter(NullFormatter())
ax.yaxis.set_major_formatter(NullFormatter())
plt.axis('tight')
plt.ylabel('Y coordinate')
plt.xlabel('X coordinate')

# Criar diretório se não existir
os.makedirs('q1/images', exist_ok=True)
plt.savefig('q1/images/pca.png', dpi=300, bbox_inches='tight')

plt.show()