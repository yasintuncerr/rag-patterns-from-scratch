# Seviye 01 — Naive RAG, Chunking ve Saf NumPy Cosine Similarity

> **Canlı İnteraktif Görselleştirici:** [NumPy L2 Norm, `V @ q` ve `argpartition` Gezgini →](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/numpy-cosine.html)

---

## 1. Boru Hattı (Ingestion & Query Pipeline)

```mermaid
flowchart LR
    subgraph Offline["Offline İndeksleme"]
        D["43 FastAPI .md\n(50.930 kelime)"] --> C["RecursiveCharacterChunker\n(1000 kar., 150 overlap)"]
        C --> E["BAAI/bge-small-en-v1.5\n(384 boyut)"]
        E --> V["NumpyCosineVectorStore\nL2-normalize (527 × 384)"]
    end

    subgraph Online["Online Sorgulama"]
        Q["Kullanıcı Sorusu"] --> EQ["embed_query\n(BGE sorgu öneki)"]
        EQ --> DOT["V_norm @ q_norm\n+ argpartition Top-5"]
        V --> DOT
        DOT --> P["Kaynaklı Prompt\n[1], [2], ..."]
        P --> LLM["Gemini 3.5 Flash Lite"]
    end
```

---

## 2. Matematiksel Temel

### A) Cosine Similarity ve L2-Normalizasyon Hilesi
İki vektör $q, v \in \mathbb{R}^d$ arasındaki kosinüs benzerliği:

$$\cos(q, v) = \frac{q \cdot v}{\|q\|_2 \, \|v\|_2}, \qquad \|v\|_2 = \sqrt{\sum_{j=1}^{d} v_j^2}$$

- Teorik aralık **`[-1, +1]`**’dir (`+1`: aynı yön, `0`: dik/alakasız, `-1`: zıt yön).
- Kayıt anında (`add`) tüm doküman vektörlerini **bir kez** kendi L2 normuna bölüp birim vektör ($\hat{v} = v / \|v\|_2$) hâline getirirsek, sorgu anında kosinüs benzerliği tek bir matris-vektör çarpımına indirgenir:

$$\text{scores} = \hat{V} \hat{q} \qquad \left(\mathbb{R}^{N \times d} \times \mathbb{R}^{d} \to \mathbb{R}^{N}\right)$$

**Sıfır vektör koruması (`np.where`):** Bir satır tamamen sıfır vektörse ($\|v\|_2 = 0$), doğrudan bölme `0 / 0 = NaN` üretir ve sıralamayı bozar. Bu yüzden:

$$\text{safe\_norm}_i = \begin{cases} \|v_i\|_2 & \text{eğer } \|v_i\|_2 > 10^{-12} \\ 1.0 & \text{aksi hâlde} \end{cases}$$

### B) `O(N)` Top-K Seçimi (`argpartition` + küçük `argsort`)
- `np.argsort(scores)` tüm $N$ elemanı baştan sona sıralar: $O(N \log N)$.
- `np.argpartition(scores, -k)[-k:]` Quickselect/Introselect ile yalnızca en büyük $k$ elemanın indeksini sağ uca ayırır ($O(N)$), ardından sadece o $k$ eleman büyükten küçüğe sıralanır ($O(k \log k)$).

---

## 3. Parametreler Nereden Geliyor? (Sıfır Sihirli Sayı)

| Parametre | Seçilen Değer | Nereden Geliyor & Uç Sınırları |
| :--- | :---: | :--- |
| `chunk_size` | `1000` kar. (~200–250 token) | `bge-small-en-v1.5` maksimum `512` token penceresine sahiptir. Çok küçük (`100` kar.) → bağlam kopar; çok büyük (`3000+` kar.) → model sınırı aşılır ve vektör bulanıklaşır. Pratik tatlı nokta: `200–500` token. |
| `chunk_overlap` | `150` kar. (~%15) | Sınırda bölünen cümlelerin iki chunk’ta da yaşaması için. `0` → sınır kaybı; `≥ chunk_size` → ilerleme adımı sıfırlanır (geçersiz). Literatür aralığı: `%10–%20`. |
| `epsilon` (norm koruması) | `1e-12` | `float32` yuvarlama hatalarında sıfır olması gereken değer bazen `1e-16` kalabilir; `> 0` yerine `> 1e-12` güvenli eşik sağlar. |
| `BGE query_prefix` | `"Represent this sentence..."` | BAAI/bge-v1.5 eğitim protokolünde asimetrik retrieval için sorgulara eklenir, dokümanlara eklenmez (resmi model kartı standardı). |
| `temperature` | `0.0` | RAG üretiminde yaratıcılık değil, tekrarlanabilir ve bağlama sadık cevap istenir. |

---

## 4. Ölçülen Baseline Skorları ve Kırılma Analizi

43 FastAPI dokümanı (**527 chunk**) × 40 Golden QA (`results/level_01_baseline.json`, ortalama retrieval: **`11.93 ms`**):

| Kategori | Recall@5 | MRR@5 | NDCG@5 | HitRate@5 |
| :--- | ---: | ---: | ---: | ---: |
| `01_basic_semantic` (8q) | `1.000` | `0.917` | `0.938` | `1.000` |
| `02_exact_term_code` (8q) | `1.000` | `1.000` | `1.000` | `1.000` |
| `03_ambiguous_multi_part` (8q) | `0.938` | `1.000` | `0.952` | `1.000` |
| `04_subtle_overlap` (8q) | **`0.750`** | **`0.667`** | **`0.688`** | **`0.750`** |
| **GENEL (32 cevaplanabilir)** | **`0.922`** | **`0.896`** | **`0.894`** | **`0.938`** |

### Naive RAG Tam Olarak Nerede Kırıldı?
1. **`q08` (`MRR = 0.333`):** *"application startup and shutdown logic"* sorusunda `deployment__concepts` (*"Running on Startup"*), asıl `advanced__lifespan`’in önüne geçti.
2. **`q23` (`Recall = 0.500`):** Çok parçalı soruda Top-5’in 4 slotu `advanced__settings`’ten dolduğu için `advanced__testing-dependencies` dışarıda kaldı.
3. **`q26` & `q27` (`Recall = 0.000`):** `global-dependencies` ve `classes-as-dependencies` sayfaları kardeş `dependencies__index` parçaları altında tamamen kayboldu.
4. **`q32` (`MRR = 0.333`):** `ge` ve `le` sayısal doğrulama parametrelerinde dense arama `tutorial__body`’yi asıl sayfanın önüne koydu.
5. **`q33–q40` (8 Tuzak Soru):** Korpusta hiç olmayan uydurma özelliklere bile dense kosinüs **`0.671 – 0.745`** gibi yüksek sahte güven skorları verdi!
