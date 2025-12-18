from sklearn import manifold
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from sklearn.datasets import load_digits
import os

digits = load_digits()
print(digits.images.shape)

X = digits.data
y = digits.target

# Aplicar todos os métodos de redução de dimensionalidade
print("Aplicando PCA...")
X_pca = PCA(n_components=2).fit_transform(X).T

print("Aplicando MDS...")
X_mds = manifold.MDS(n_components=2, n_init=4, init='random').fit_transform(X).T

print("Aplicando Isomap...")
X_iso = manifold.Isomap(n_neighbors=10, n_components=2).fit_transform(X).T

print("Aplicando LLE...")
X_lle = manifold.LocallyLinearEmbedding(n_neighbors=10, n_components=2, method='standard').fit_transform(X).T

print("Aplicando t-SNE...")
X_tsne = manifold.TSNE(n_components=2, init='pca', random_state=0).fit_transform(X).T

# Criar figura com subplots
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Comparação de Métodos de Redução de Dimensionalidade - Digits Dataset', fontsize=16)

# Lista de resultados e títulos
results = [
    (X_pca, 'PCA'),
    (X_mds, 'MDS'),
    (X_iso, 'Isomap'),
    (X_lle, 'LLE'),
    (X_tsne, 't-SNE')
]

# Plotar cada método
for idx, (X_transformed, title) in enumerate(results):
    row = idx // 3
    col = idx % 3
    ax = axes[row, col]
    
    scatter = ax.scatter(X_transformed[0], X_transformed[1], c=y, cmap='tab10', s=10)
    ax.set_title(title, fontsize=14)
    ax.xaxis.set_major_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(NullFormatter())
    ax.set_xlabel('X coordinate')
    ax.set_ylabel('Y coordinate')

# Remover o subplot vazio (posição 2,2)
axes[1, 2].axis('off')

# Ajustar layout antes de adicionar colorbar
plt.tight_layout(rect=[0, 0, 0.92, 0.96])

# Adicionar colorbar única para todos os subplots
cbar = fig.colorbar(scatter, ax=axes, orientation='vertical', fraction=0.02, pad=0.02, shrink=0.8)
cbar.set_label('Digit Label', fontsize=12)

# Criar diretório se não existir
os.makedirs('q1/images', exist_ok=True)
plt.savefig('q1/images/all_algorithms.png', dpi=300, bbox_inches='tight')

plt.show()
