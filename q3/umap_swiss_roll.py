import umap
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from sklearn import datasets
import os

n_points = 2000
X, color = datasets.make_swiss_roll(n_points, random_state=0)

# Hiperparâmetros para análise
n_neighbors_list = [5, 15, 50]
min_dist_list = [0.0, 0.1, 0.5]

# Criar figura com subplots (3x3 para cada combinação)
fig, axes = plt.subplots(3, 3, figsize=(15, 15))
fig.suptitle('UMAP - Swiss Roll Dataset\nAnálise de Hiperparâmetros (n_neighbors vs min_dist)', fontsize=16)

for i, n_neighbors in enumerate(n_neighbors_list):
    for j, min_dist in enumerate(min_dist_list):
        print(f"Aplicando UMAP com n_neighbors={n_neighbors}, min_dist={min_dist}...")
        
        reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_components=2, random_state=42)
        X_umap = reducer.fit_transform(X).T
        
        ax = axes[i, j]
        scatter = ax.scatter(X_umap[0], X_umap[1], c=color, cmap=plt.cm.Spectral, s=5)
        ax.set_title(f'n_neighbors={n_neighbors}, min_dist={min_dist}', fontsize=10)
        ax.xaxis.set_major_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(NullFormatter())
        
        if j == 0:
            ax.set_ylabel(f'n_neighbors={n_neighbors}', fontsize=12)
        if i == 0:
            ax.set_xlabel(f'min_dist={min_dist}', fontsize=12)

# Ajustar layout
plt.tight_layout(rect=[0, 0, 0.92, 0.96])

# Adicionar colorbar
cbar = fig.colorbar(scatter, ax=axes, orientation='vertical', fraction=0.02, pad=0.02, shrink=0.8)
cbar.set_label('Position', fontsize=12)

# Criar diretório se não existir
os.makedirs('q3/images', exist_ok=True)
plt.savefig('q3/images/umap_swiss_roll.png', dpi=300, bbox_inches='tight')

plt.show()

# Análise textual
print("\n" + "="*80)
print("ANÁLISE DOS HIPERPARÂMETROS UMAP - SWISS ROLL DATASET")
print("="*80)
print("""
n_neighbors (número de vizinhos):
- Valores baixos (5): Foco na estrutura local, pode fragmentar o manifold
- Valores médios (15): Melhor "desenrolamento" do Swiss Roll
- Valores altos (50): Pode perder detalhes locais, mas preserva continuidade global

min_dist (distância mínima):
- Valores baixos (0.0): Preserva melhor a estrutura do manifold, pontos agrupados
- Valores médios (0.1): Boa visualização com algum espaçamento
- Valores altos (0.5): Mais dispersão, pode perder relações de proximidade

Para o Swiss Roll, n_neighbors maiores (15-50) com min_dist baixo (0.0-0.1) 
geralmente conseguem "desenrolar" melhor o manifold, preservando a ordem 
das cores (continuidade da estrutura original).
""")
