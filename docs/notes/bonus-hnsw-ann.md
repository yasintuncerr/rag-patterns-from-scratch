# Bonus Teori Notu — ANN İndeksleri ve HNSW (Hierarchical Navigable Small World)

> **Canlı İnteraktif Görselleştirici:** [3 Katmanlı HNSW Arama, Üstel Dağılım &amp; RNG Mercek Budama Gezgini →](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/hnsw.html)

---

## 1. Neden Klasik Ağaçlar (AVL, Red-Black, B+ Tree, KD-Tree) 768 Boyutta Çalışmaz?

- **AVL / Red-Black / B+ Tree:** Tek boyutlu tam sıralama (`x < 50` sola, `x > 50` sağa) varsayar. 768 boyutlu vektörlerde tek bir sıralama çizgisi yoktur.
- **KD-Tree / R-Tree:** 2D–3D haritada harika çalışır ama boyut 20–50’yi geçince **Boyut Laneti (Curse of Dimensionality)** nedeniyle arama bölgesi ağacın neredeyse her dalını keser; budama (pruning) çöker.
- **Exact Brute-Force (`NumpyCosineVectorStore`):** 500–20.000 vektörde (< 2 ms) %100 kesinlikle harikadır; ama 10 milyon vektörde `O(N · d)` saniyeler sürer.

Bu yüzden büyük ölçekli vektör veritabanları (Qdrant, `pgvector`, Milvus, FAISS) **ANN (Approximate Nearest Neighbor)** indeksleri — özellikle **HNSW** — kullanır.

---

## 2. HNSW’nin Soy Ağacı (4 Atası)

```mermaid
flowchart LR
    D["Delaunay Grafı\n(Komşuya greedy sıçrama)"] --> SW["Küçük Dünya Ağları\n(Kleinberg: uzun köprüler)"]
    SW --> NSW["NSW (2014)\n(Tek katmanlı graf,\nhub şişmesi: O(log² N))"]
    SL["Skip List (1990)\n(Olasılıksal üstel katmanlar)"] --> HNSW["HNSW (2016)\n(Katmanlı graf + sabit M:\nO(log N))"]
    NSW --> HNSW
```

---

## 3. HNSW’nin 3 Matematiksel Çekirdeği

### A) Olasılıksal Katman Atama (Skip List Mirası)
Yeni bir vektör $x$ eklenirken maksimum katmanı $l$, $U \sim \text{Uniform}(0, 1)$ ve $m_L = \frac{1}{\ln(M)}$ ile seçilir:

$$l = \left\lfloor -\ln(U) \cdot m_L \right\rfloor \quad \implies \quad P(l \ge k) = M^{-k}, \qquad L_{\max} \approx \log_M(N)$$

*(Örneğin $N = 10^6$ ve $M = 16$ için yalnızca $\approx 5$ katman oluşur.)*

### B) Katman İçi Arama ve Durma Koşulu (`SEARCH_LAYER`)
- **Üst katmanlarda ($k \ge 1$):** `ef = 1` ile saf greedy iniş yapılır (en yakın komşuya atla, yerel minimumda bir alt katmana in).
- **Katman 0’da (`ef = ef_search`):** Aday min-heap’inden en yakın düğüm $c = \arg\min_{u \in C} d(q, u)$ ile en iyi sonuçlar max-heap’indeki en uzak düğüm $f = \arg\max_{w \in W} d(q, w)$ kıyaslanır:

$$d(q, c) > d(q, f) \implies \text{DUR}$$

### C) Çeşitlilik Sezgiseli (RNG Mercek / Lune Budaması)
Adaylar $d(x, e)$’ye göre artan sırada taranır. Daha önce seçilen komşular $R$ iken aday $e$’nin kabul şartı:

$$\forall r \in R: \quad d(x, e) < d(r, e)$$

Geometrik olarak $B(x, d(x,e)) \cap B(e, d(x,e))$ merceği içinde zaten bir $r \in R$ varsa $e$ budanır; böylece tüm bağlantılar aynı kümeye yığılmak yerine farklı yönlere köprü kurar.

---

## 4. Parametreler Nereden Geliyor? (Sıfır Sihirli Sayı)

| Parametre | Tipik Varsayılan | Nereden Geliyor & Trade-off |
| :--- | :---: | :--- |
| **`M`** | `16` (`[8, 64]`) | Düğüm başına maksimum kenar sayısı (Katman 0’da `2M`). Çok küçük (`4`) → graf kopuklaşır, recall düşer; çok büyük (`64`) → RAM ve build süresi katlanır. |
| **`m_L`** | `1 / ln(M)` | Makalenin (Malkov & Yashunin, 2016) teorik optimumu: her katmanda düğüm sayısını `M` kat seyreltir, böylece her katmandaki ortalama sıçrama sayısı sabit kalır (`O(log N)`). |
| **`ef_construction`** | `64 – 200` | İndeks inşa edilirken her yeni düğüm için aday havuzu genişliği. Yüksek değer → daha kaliteli graf, daha yavaş build (sorgu RAM’ini artırmaz). |
| **`ef_search`** | `40 – 128` | Sorgu anındaki Katman 0 beam genişliği (`ef_search ≥ top_k` zorunlu). İndeksi yeniden kurmadan sorgu başına **hız ↔ recall** dengesini ayarlar. |
