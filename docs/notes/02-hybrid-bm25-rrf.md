# Seviye 02 — Hybrid Search: Sıfırdan Okapi BM25 ve Reciprocal Rank Fusion (RRF)

> **Canlı İnteraktif Görselleştirici:** [BM25 Doygunluk Eğrisi &amp; RRF Gezgini →](https://yasintuncerr.github.io/rag-patterns-from-scratch/visualizers/bm25-curve.html)

---

## 1. Mimari Akış

```mermaid
flowchart LR
    Q["Kullanıcı Sorusu Q"] --> D["Dense: BGE Cosine\n(Semantik — Top-20)"]
    Q --> S["Sparse: Okapi BM25\n(Inverted Index — Top-20)"]
    D --> RRF["Reciprocal Rank Fusion\nRRF(d) = Σ w / (k + rank)"]
    S --> RRF
    RRF --> K["Top-5 Chunk -> LLM"]
```

- **BM25** hiç semantik değildir; tam kelime/parametre eşleşmesini (`ge`, `le`, `convert_underscores`, `shortcut`) jilet gibi yakalar.
- **Dense** tamamen semantiktir; eş anlamlı ve dolaylı soruları yakalar.
- **RRF** ham skor ölçeklerini (Cosine `[-1, +1]` vs BM25 `[0, +∞)`) çöpe atıp yalnızca **sıra numaralarını (`rank`)** birleştirir.

---

## 2. BM25 Formülünün 3 Adımlı Cebirsel Türetmesi

Sorgu $Q = \{q_1, \dots, q_n\}$ ve tek bir chunk $D$ için:

$$\text{BM25}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

Bu kesir nereden geliyor? 3 basit adımda kuralım:

### Adım 1 — Hiperbolik Doygunluk: $\frac{f}{f + k_1}$
Pay ve paydayı $f$ ile böldüğümüzde:

$$\frac{f}{f + k_1} = \frac{1}{1 + \frac{k_1}{f}}$$

- $f \to \infty$ iken $\frac{k_1}{f} \to 0$ → oran asla `1`’i geçemez (**doygunluk**).
- $f = k_1$ olduğunda değer tam $\frac{1}{2}$’dir (tavanın yarısı).
- $k_1$ küçükse eğri çok erken tavana yapışır; $k_1$ büyükse kelime tekrarları daha uzun süre ödüllendirilir.

### Adım 2 — Paydaki $(k_1 + 1)$ Nereden Geldi? (Sadece Ölçekleme!)
Kelime ortalama uzunlukta bir dokümanda **tam 1 kez** geçtiğinde ($f = 1$), $\frac{1}{1 + k_1}$ yerine tam **`1.0`** çıksın (yani skor saf `1 × IDF` olsun) diye kesri $(k_1 + 1)$ ile çarparız:

$$\frac{f \cdot (k_1 + 1)}{f + k_1} \qquad \implies \quad f = 1 \text{ iken } 1.0, \quad f \to \infty \text{ iken tavan } (k_1 + 1)$$

### Adım 3 — `b` Nedir ve Paydada Neden $k_1 \cdot B$ Çarpılıyor?
Uzun bir doküman ya birden fazla konuyu topladığı için uzundur (**Scope** — ceza `1`) ya da aynı konuyu uzatarak anlattığı için uzundur (**Verbosity** — ceza $|D|/\text{avgdl}$). **`b ∈ [0, 1]`** bu iki uç arasındaki doğrusal karışım ağırlığıdır:

$$B = (1 - b) \cdot 1 + b \cdot \frac{|D|}{\text{avgdl}}$$

Ham frekansı uzunluk faktörüne bölerek **etkin frekans** $f' = f / B$ tanımlayıp Adım 2’de yerine koyar, ardından pay ve paydayı $B$ ile genişletirsek:

$$\frac{f' \cdot (k_1 + 1)}{f' + k_1} = \frac{\frac{f}{B} \cdot (k_1 + 1)}{\frac{f}{B} + k_1} \;\xrightarrow{\times B / B}\; \frac{f \cdot (k_1 + 1)}{f + k_1 \cdot B}$$

### IDF (Ters Doküman Sıklığı)

$$\text{IDF}(q_i) = \ln\!\left(\frac{N - n(q_i) + 0.5}{n(q_i) + 0.5} + 1\right)$$

- `0.5` (Laplace düzeltmesi) sıfıra bölmeyi önler.
- `+ 1` (Lucene / BM25+ tabanı) dokümanların %50’sinden fazlasında geçen yaygın kelimelerin IDF’inin negatif çıkmasını engeller (`IDF ≥ 0`).

---

## 3. Reciprocal Rank Fusion (RRF)

$$\text{RRF}(d) = \sum_{r \in R} \frac{w_r}{k + \text{rank}_r(d)}$$

- Ham skorlar kullanılmaz; her `chunk_id` için listelerdeki 1’den başlayan sıra numarası (`rank`) toplanır.
- İki motorun da üst sıralarda onayladığı **uzlaşma (consensus)** parçası ($\approx \frac{1}{63} + \frac{1}{61} = 0.0323$), tek motorun yanılıp `#1` yaptığı parçayı ($\frac{1}{61} = 0.0164$) daima ikiye katlayarak yener.

---

## 4. Parametreler Nereden Geliyor? (Sıfır Sihirli Sayı)

| Parametre | Varsayılan | Nereden Geliyor? | Uç Sınırları & Deneysel Aralık |
| :--- | :---: | :--- | :--- |
| **`k₁`** (BM25) | `1.5` | Robertson & Walker TREC deneyleri | `k₁ = 0` → sadece var/yok (tekrar etkisiz); `k₁ → ∞` → doygunluksuz doğrusal TF. Deneysel aralık: **`[1.2, 2.0]`** (Elasticsearch `1.2`, `rank_bm25` `1.5`). |
| **`b`** (BM25) | `0.75` | Robertson & Zaragoza BM25 standardı | `b = 0` → uzunluk tamamen etkisiz; `b = 1` → tam orantılı uzunluk cezası. Standart aralık: **`[0.5, 0.8]`**. |
| **`k`** (RRF) | `60` | Cormack, Clarke & Buettcher (SIGIR 2009) | `k = 1` → `#1` aşırı diktatör (`5.5×` fark); `k = 1000` → sıralama bilgisi kaybolur (`1.009×`). **`[40, 100]`** arası düz plato; `60` büyülü sayı değil, platonun ortasındaki yuvarlak konvansiyon. |
| **`w_dense`, `w_bm25`** | `1.0`, `1.0` | Orijinal RRF eşit oy (parametresiz) | Sadece oran (`w_dense / w_bm25`) önemlidir. `w_bm25 = 0` → saf Dense; `w_dense = 0` → saf BM25. BEIR ve teknik dokümanlarda optimum oran genelde **`1:1` – `2:1` (`Dense ≥ BM25`)**. |
| **`candidate_k`** | `max(20, 4×top_k)` | Kesişim havuzu genişliği | Çok dar (`5`) → iki listenin kesişimi kaybolur; çok geniş (`200`) → RRF’ye alakasız gürültü girer. Pratik aralık: **`3×–5× top_k`** (en az `20`). |

---

## 5. Kendi Korpusumuzdaki Kontrollü Deney ve Hassasiyet (Ablation) Sonuçları

### A) Seviye 01 vs. Seviye 02 (Aynı Chunker, Embedder, Prompt, LLM)

| Metrik (32 cevaplanabilir soru) | Seviye 01 (Pure Dense) | Pure BM25 | **Seviye 02 (Hybrid RRF 1:1)** | Fark (L01 → L02) |
| :--- | ---: | ---: | ---: | ---: |
| **Recall@5** | `0.922` | `0.953` | **`0.953`** | **`+0.031`** |
| **MRR@5** | `0.896` | `0.875` | **`0.953`** | **`+0.057`** |
| **NDCG@5** | `0.894` | `0.884` | **`0.945`** | **`+0.051`** |
| **HitRate@5** | `0.938` | `0.969` | **`0.969`** | **`+0.031`** |
| **`04_subtle_overlap` MRR@5** | `0.667` | — | **`0.875`** | **`+0.208`** |

**Kritik bulgu (1 + 1 > 2):** Pure Dense (`0.896`) ve Pure BM25 (`0.875`) tek başlarına 0.90’ın altında kalırken, RRF birleşimi ikisini de geçip **`0.953 MRR`**’a çıktı!

### B) Ağırlık & `rrf_k` Hassasiyet Deneyi (Sıfır Varsayım, Birebir Ölçüm)

| `w_dense`, `w_bm25` | Recall@5 | MRR@5 | NDCG@5 | `q05` MRR | `q27` MRR | `q32` MRR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `(1.0, 0.0)` Pure Dense | `0.922` | `0.896` | `0.894` | `1.000` | `0.000` | `0.333` |
| `(0.0, 1.0)` Pure BM25 | `0.953` | `0.875` | `0.884` | `0.250` | `1.000` | `1.000` |
| `(1.0, 1.5)` BM25 ağır | `0.953` | `0.917` | `0.915` | `0.333` | `1.000` | `1.000` |
| **`(1.0, 1.0)` Equal RRF** | **`0.953`** | **`0.953`** | **`0.945`** | `0.500` | `1.000` | `1.000` |
| **`(1.5, 1.0)` Dense+** | **`0.953`** | **`0.953`** | **`0.945`** | `1.000` | `0.500` | `1.000` |

- **`rrf_k` taraması (`weights = 1:1`):** `k = 1` ve `10`’da `NDCG@5 = 0.943` iken **`k = 40, 60, 100`** tamamen düz plato (`NDCG@5 = 0.945`, `MRR@5 = 0.953`).
- **Kalan 3 hedef:** `q23` (çok parçalı soru → Seviye 03 Multi-Query), `q26` (125 kelimelik `global-dependencies` → Seviye 03/04), `q05` (`MRR = 0.5` → Seviye 04 Cross-Encoder Reranker).
