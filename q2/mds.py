from sklearn import manifold, datasets
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import os

n_points = 2000
X, color = datasets.make_swiss_roll(n_points, random_state=0)

# Método MDS (usando n_init=1 e max_iter=300 para acelerar)
X_mds = manifold.MDS(n_components=2, n_init=1, max_iter=300, random_state=0).fit_transform(X).T

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(1, 1, 1)
plt.scatter(X_mds[0], X_mds[1], c=color, cmap=plt.cm.Spectral)
plt.colorbar(label='Position')
plt.title("MDS - Swiss Roll")
ax.xaxis.set_major_formatter(NullFormatter())
ax.yaxis.set_major_formatter(NullFormatter())
plt.axis('tight')
plt.ylabel('Y coordinate')
plt.xlabel('X coordinate')

# Criar diretório se não existir
os.makedirs('q2/images', exist_ok=True)
plt.savefig('q2/images/mds.png', dpi=300, bbox_inches='tight')

plt.show()
