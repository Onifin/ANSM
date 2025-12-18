from sklearn.decomposition import PCA
from sklearn import datasets
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import os

n_points = 2000
X, color = datasets.make_swiss_roll(n_points, random_state=0)

# Método PCA
X_pca = PCA(n_components=2).fit_transform(X).T

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(1, 1, 1)
plt.scatter(X_pca[0], X_pca[1], c=color, cmap=plt.cm.Spectral)
plt.colorbar(label='Position')
plt.title("PCA - Swiss Roll")
ax.xaxis.set_major_formatter(NullFormatter())
ax.yaxis.set_major_formatter(NullFormatter())
plt.axis('tight')
plt.ylabel('Y coordinate')
plt.xlabel('X coordinate')

# Criar diretório se não existir
os.makedirs('q2/images', exist_ok=True)
plt.savefig('q2/images/pca.png', dpi=300, bbox_inches='tight')

plt.show()
