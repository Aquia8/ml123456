import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors
from scipy.cluster.hierarchy import dendrogram, linkage

# Настройка графиков
plt.rcParams['figure.dpi'] = 110

# ==========================================
# 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ==========================================
records = []
plant_names = []

with open('plants.data', 'r', encoding='latin-1') as f:
    for line in f:
        parts = [p.strip() for p in line.strip().split(',') if p.strip()]
        if len(parts) > 1:
            plant_names.append(parts[0])
            records.append(parts[1:])

mlb = MultiLabelBinarizer()
X_full = pd.DataFrame(mlb.fit_transform(records), columns=mlb.classes_)
print(f"Полный датасет: {X_full.shape[0]} растений, {X_full.shape[1]} регионов (признаков).")

# Берём воспроизводимую подвыборку для корректной и быстрой работы всех 3 алгоритмов
MAX_SAMPLES = 3000
if len(X_full) > MAX_SAMPLES:
    X_df = X_full.sample(n=MAX_SAMPLES, random_state=42).reset_index(drop=True)
    print(f"Для экспериментов взята подвыборка: {X_df.shape[0]} объектов.")
else:
    X_df = X_full.copy()

# Пункт 1 задания: Масштабирование признаков (Scaling)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_df)

# PCA до 2 компонент (для красивой визуализации кластеров на графиках)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)


# ==========================================
# 2. АЛГОРИТМ 1: K-MEANS (Подбор k)
# ==========================================
print("\n--- Эксперимент 1: K-Means ---")
k_range = range(2, 13)
inertias = []
sil_kmeans = []

for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    lbl = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_kmeans.append(silhouette_score(X_scaled, lbl))

# Графики подбора k для K-Means
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(k_range, inertias, marker='o')
axes[0].set_title('K-Means: Метод локтя (Inertia)')
axes[0].set_xlabel('Количество кластеров (k)')
axes[0].set_ylabel('Inertia')
axes[0].grid(True)

axes[1].plot(k_range, sil_kmeans, marker='o', color='green')
axes[1].set_title('K-Means: Коэффициент силуэта')
axes[1].set_xlabel('Количество кластеров (k)')
axes[1].set_ylabel('Silhouette Score')
axes[1].grid(True)
plt.tight_layout()
plt.show()

best_k_km = list(k_range)[int(np.argmax(sil_kmeans))]
best_km = KMeans(n_clusters=best_k_km, n_init=10, random_state=42)
labels_km = best_km.fit_predict(X_scaled)
print(f"Оптимальное k для K-Means: {best_k_km} (Silhouette = {max(sil_kmeans):.4f})")


# ==========================================
# 3. АЛГОРИТМ 2: AGGLOMERATIVE CLUSTERING
# ==========================================
print("\n--- Эксперимент 2: Agglomerative Clustering ---")
# Дендрограмма на первых 150 объектах для отчёта
plt.figure(figsize=(10, 4))
Z = linkage(X_scaled[:150], method='ward')
dendrogram(Z, truncate_mode='lastp', p=25)
plt.title('Дендрограмма иерархической кластеризации (метод Ward)')
plt.xlabel('Кластеры')
axes_y = plt.ylabel('Евклидово расстояние')
plt.tight_layout()
plt.show()

agg_history = []
best_agg_score = -1
best_agg_params = {}
labels_agg = None

for link in ['ward', 'complete', 'average']:
    scores_for_link = []
    for k in k_range:
        agg = AgglomerativeClustering(n_clusters=k, linkage=link)
        lbl = agg.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, lbl)
        scores_for_link.append(score)
        agg_history.append({'linkage': link, 'k': k, 'silhouette': score})
        if score > best_agg_score:
            best_agg_score = score
            best_agg_params = {'n_clusters': k, 'linkage': link}
            labels_agg = lbl

# График зависимости качества от linkage и числа кластеров
agg_df = pd.DataFrame(agg_history)
plt.figure(figsize=(7, 4))
for link in ['ward', 'complete', 'average']:
    sub = agg_df[agg_df['linkage'] == link]
    plt.plot(sub['k'], sub['silhouette'], marker='o', label=f'linkage={link}')
plt.title('Agglomerative: подбор linkage и числа кластеров')
plt.xlabel('Количество кластеров (k)')
plt.ylabel('Silhouette Score')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"Лучшие параметры Agglomerative: {best_agg_params} (Silhouette = {best_agg_score:.4f})")


# ==========================================
# 4. АЛГОРИТМ 3: DBSCAN
# ==========================================
print("\n--- Эксперимент 3: DBSCAN ---")
nn = NearestNeighbors(n_neighbors=5).fit(X_scaled)
distances, _ = nn.kneighbors(X_scaled)
k_distances = np.sort(distances[:, -1])

plt.figure(figsize=(7, 4))
plt.plot(k_distances)
plt.title('DBSCAN: график расстояний до 5-го соседа (поиск eps)')
plt.xlabel('Объекты (отсортированные)')
plt.ylabel('Расстояние (eps)')
plt.grid(True)
plt.tight_layout()
plt.show()

# Берём положительные расстояния для формирования сетки eps
pos_dist = k_distances[k_distances > 0]
eps_candidates = np.unique(np.round(np.quantile(pos_dist, np.linspace(0.10, 0.90, 9)), 2))
eps_candidates = eps_candidates[eps_candidates > 0]

best_db_score = -1
best_db_params = None
labels_db = None

for eps in eps_candidates:
    for ms in [3, 5, 10, 15]:
        db = DBSCAN(eps=float(eps), min_samples=ms)
        lbl = db.fit_predict(X_scaled)
        n_clusters = len(set(lbl)) - (1 if -1 in lbl else 0)
        noise_pct = (np.sum(lbl == -1) / len(lbl)) * 100

        # Отбираем адекватные разбиения (>= 2 кластеров и шум < 50%)
        if n_clusters >= 2 and noise_pct < 50:
            mask = lbl != -1
            if len(set(lbl[mask])) >= 2:
                score = silhouette_score(X_scaled[mask], lbl[mask])
                if score > best_db_score:
                    best_db_score = score
                    best_db_params = {
                        'eps': float(eps),
                        'min_samples': ms,
                        'n_clusters': n_clusters,
                        'noise_%': round(noise_pct, 1)
                    }
                    labels_db = lbl

# Если при шуме < 50% не нашлось >= 2 кластеров, ослабим порог
if labels_db is None:
    for eps in eps_candidates:
        for ms in [3, 5, 10]:
            db = DBSCAN(eps=float(eps), min_samples=ms)
            lbl = db.fit_predict(X_scaled)
            mask = lbl != -1
            if len(set(lbl[mask])) >= 2:
                score = silhouette_score(X_scaled[mask], lbl[mask])
                if score > best_db_score:
                    best_db_score = score
                    best_db_params = {
                        'eps': float(eps),
                        'min_samples': ms,
                        'n_clusters': len(set(lbl[mask])),
                        'noise_%': round((~mask).mean() * 100, 1)
                    }
                    labels_db = lbl

print(f"Лучшие параметры DBSCAN: {best_db_params} (Silhouette = {best_db_score:.4f})")


# ==========================================
# 5. СРАВНЕНИЕ АЛГОРИТМОВ И ИТОГОВЫЕ ГРАФИКИ
# ==========================================
def evaluate(name, X, labels):
    unique = set(labels)
    n_clusters = len(unique) - (1 if -1 in unique else 0)
    noise_pct = (np.sum(labels == -1) / len(labels)) * 100
    mask = labels != -1

    if len(set(labels[mask])) < 2:
        return {
            'Алгоритм': name, 'Кластеров': n_clusters, 'Шум (%)': round(noise_pct, 2),
            'Silhouette (↑)': None, 'Calinski-Harabasz (↑)': None, 'Davies-Bouldin (↓)': None
        }

    return {
        'Алгоритм': name,
        'Кластеров': n_clusters,
        'Шум (%)': round(noise_pct, 2),
        'Silhouette (↑)': round(silhouette_score(X[mask], labels[mask]), 4),
        'Calinski-Harabasz (↑)': round(calinski_harabasz_score(X[mask], labels[mask]), 2),
        'Davies-Bouldin (↓)': round(davies_bouldin_score(X[mask], labels[mask]), 4)
    }

summary = [
    evaluate(f'K-Means (k={best_k_km})', X_scaled, labels_km),
    evaluate(f'Agglomerative (k={best_agg_params["n_clusters"]}, {best_agg_params["linkage"]})', X_scaled, labels_agg),
]
if labels_db is not None:
    summary.append(evaluate(f'DBSCAN (eps={best_db_params["eps"]}, ms={best_db_params["min_samples"]})', X_scaled, labels_db))
else:
    summary.append({'Алгоритм': 'DBSCAN (не найдено >=2 кластеров)', 'Кластеров': 0, 'Шум (%)': 100.0,
                    'Silhouette (↑)': None, 'Calinski-Harabasz (↑)': None, 'Davies-Bouldin (↓)': None})

summary_df = pd.DataFrame(summary)
print("\n=== ИТОГОВАЯ ТАБЛИЦА СРАВНЕНИЯ ===")
print(summary_df.to_string(index=False))

# Визуализация кластеров всех 3 алгоритмов в 2D (PCA)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
models_vis = [
    (f'K-Means (k={best_k_km})', labels_km),
    (f'Agglomerative (k={best_agg_params["n_clusters"]}, {best_agg_params["linkage"]})', labels_agg),
    (f'DBSCAN (eps={best_db_params["eps"]})' if labels_db is not None else 'DBSCAN (нет кластеров)',
     labels_db if labels_db is not None else np.zeros(len(X_pca)))
]

for ax, (title, lbl) in zip(axes, models_vis):
    ax.scatter(X_pca[:, 0], X_pca[:, 1], c=lbl, cmap='tab20', s=12, alpha=0.75)
    ax.set_title(title)
    ax.set_xlabel('PCA 1')
    ax.set_ylabel('PCA 2')

plt.tight_layout()
plt.show()


# ==========================================
# 6. ИНТЕРПРЕТАЦИЯ КЛАСТЕРОВ (для выводов в отчёт)
# ==========================================
# Выбираем алгоритм с максимальным Silhouette (исключая пустые результаты)
valid_models = [
    ('K-Means', labels_km, summary[0]['Silhouette (↑)']),
    ('Agglomerative', labels_agg, summary[1]['Silhouette (↑)']),
]
if labels_db is not None and summary[2]['Silhouette (↑)'] is not None:
    valid_models.append(('DBSCAN', labels_db, summary[2]['Silhouette (↑)']))

best_model_name, best_labels, best_score = max(valid_models, key=lambda x: x[2])
print(f"\nЛучший алгоритм по коэффициенту силуэта: {best_model_name} (Silhouette = {best_score})")
print("\nХарактерные регионы (топ-5 штатов) для каждого полученного кластера:")

X_analysis = X_df.copy()
X_analysis['cluster'] = best_labels
for cl in sorted(X_analysis['cluster'].unique()):
    if cl == -1:
        continue
    subset = X_analysis[X_analysis['cluster'] == cl].drop(columns=['cluster'])
    top_states = subset.mean().sort_values(ascending=False).head(5)
    states_str = ", ".join([f"{st} ({val*100:.0f}%)" for st, val in top_states.items()])
    print(f"  Кластер {cl} (объектов: {len(subset)}): {states_str}")
