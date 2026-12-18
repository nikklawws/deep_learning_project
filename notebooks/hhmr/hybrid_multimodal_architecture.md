# Hierarchical Hybrid Multimodal Retriever (HHMR)

**Architecture proposal — There's Layers to This**  
**Task:** Wikipedia article retrieval from text, images, or combined text–image queries  
**Primary metric:** MRR@10  
**Reference:** fine-tuned UniVL-DR  
**Status:** proposed architecture; not implemented or evaluated as an integrated system

## 1. Objective

We propose a hybrid retrieval architecture that combines lexical, semantic and visual evidence to retrieve Wikipedia articles. The architecture builds on our previous ML6 retrieval challenge, retaining BM25, BGE passage embeddings, parent representations derived from Qwen, local image matching and weighted reciprocal rank fusion (WRRF). We extend that design with DINOv2 to provide a complementary global visual representation.

Rather than forcing all modalities into one embedding space, we use independent retrievers specialised for different notions of relevance. Their rankings are combined at the article level using WRRF. The pretrained neural encoders remain frozen. No regression model, neural gating mechanism, cross-encoder reranker or encoder fine-tuning is required for the proposed initial system.

Our research question is:

> Can hierarchical, modality-specific hybrid retrieval with weighted reciprocal rank fusion outperform a fine-tuned unified vision–language retriever on Wikipedia article retrieval, particularly under textual and visual corruption, without updating pretrained encoder parameters?

## 2. Reference architecture and motivation

UniVL-DR (Liu et al., 2023; [R1]) uses the CLIP ViT-B/32 architecture to represent text and images in a shared 512-dimensional space. Text passages are encoded by CLIP's text encoder, while image candidates combine visual and caption representations by vector addition. The project adapts the method to image-only and combined queries, using the corresponding image embedding or the sum of text and image embeddings before normalisation. The model is subsequently fine-tuned on the Wikipedia query benchmark.

The local replication report describes 9,894 usable articles, 28,198 images and 1,800 evaluation queries. In `wiki_eval.ipynb`, the text candidate is constructed from the first 1,000 characters of the article text field; the CLIP tokenizer imposes its 77-position limit. Image candidates use the associated article title as caption. These are properties of the project's Wikipedia adaptation, rather than universal limitations of all dual-encoder retrieval architectures.

### 2.1. Baseline performance

The following values come from Tables 4 and 5 of `replication_report.md`. They are mean MRR@10 percentages from five-fold cross-validation, not results from the proposed architecture.

| Query condition | Queries | Zero-shot | Fine-tuned |
| --- | ---: | ---: | ---: |
| Text | 100 | 70.04 | 79.89 |
| Text with typos | 100 | 51.89 | 66.19 |
| Image | 300 | 98.26 | 99.83 |
| Image, corruption 1 | 300 | 80.51 | 89.49 |
| Image, corruption 2 | 300 | 64.38 | 82.32 |
| Image, corruption 3 | 300 | 51.14 | 72.10 |
| Text + image | 100 | 99.33 | 99.25 |
| Text with typos + image | 100 | 98.67 | 98.00 |
| Text + corrupted image | 100 | 77.06 | 85.38 |
| Text with typos + corrupted image | 100 | 82.62 | 88.77 |
| **All** | **1,800** | **75.69 ± 2.57** | **86.04 ± 1.63** |

On the separate 540-query test split, the fine-tuned reference achieves 85.21% MRR@10, compared with 76.87% for zero-shot UniVL-DR on that same split. The two evaluation protocols should not be mixed.

The principal opportunities are typo robustness and the three image-corruption conditions. Corrupted image-only queries constitute 900/1,800 = 50% of the benchmark. A ten-percentage-point improvement in each of these three conditions would therefore improve overall MRR@10 by five percentage points, assuming unchanged performance elsewhere.

### 2.2. Design rationale

| Observed constraint or plausible failure mode | Architectural response | Basis |
| --- | --- | --- |
| Short text input in the baseline adaptation | Index the article body and overlapping passages; add long-context parent embeddings | Multi-granularity retrieval [R2, R3] |
| Dense similarity can overlook exact rare terms | Retain BM25 alongside dense encoders | Probabilistic IR and hybrid retrieval [R4, R5, R6] |
| A single highly relevant passage may not imply that the article as a whole is relevant | Combine BGE child and Qwen parent rankings | Multi-granularity representations [R2, R3]; ML6 design |
| Global visual embeddings need not preserve exact local correspondences | Retain RootSIFT instance matching | Local feature retrieval [R7, R8] |
| Local features can fail on smooth or heavily degraded images | Add a global DINOv2 branch | Self-supervised visual features and local–global complementarity [R9, R10] |
| Equal-coefficient embedding addition does not explicitly control the relative influence of retrieval experts | Fuse independently ranked articles using fixed, validation-selected weights | RRF and hybrid fusion [R6, R11] |
| Re-encoding the corpus after encoder updates increases experimental cost | Use frozen pretrained representations and cache all retrieval outputs | Pretrained model design [R2, R3, R9]; engineering decision |

These are hypotheses motivated by the reference results and literature, not experimentally established causes of every UniVL-DR error. A component may fail to improve the benchmark despite its theoretical motivation.

## 3. Overall architecture

```mermaid
flowchart TD
    Q["Query: text, image, or both"] --> M["Determine available modalities"]
    M -->|Text available| T["Text query"]
    M -->|Image available| I["Image query"]

    subgraph TEXT["Text retrieval"]
        T --> B["BM25: lexical retrieval"]
        T --> G["BGE-small: passage retrieval"]
        T --> P["Qwen3: parent retrieval"]
        B --> BR["BM25 article ranking"]
        G --> GA["Maximum passage similarity per article"]
        GA --> GR["BGE article ranking"]
        P --> PR["Qwen article ranking"]
    end

    subgraph IMAGE["Image retrieval"]
        I --> O["Original image"]
        I --> N["Median-filtered image"]
        O --> R["RootSIFT matching"]
        N --> R
        R --> RA["Best view and image match per article"]
        RA --> RR["RootSIFT article ranking"]
        I --> D["DINOv2: global visual retrieval"]
        D --> DA["Maximum image similarity per article"]
        DA --> DR["DINOv2 article ranking"]
    end

    BR --> F["Weighted reciprocal rank fusion"]
    GR --> F
    PR --> F
    RR --> F
    DR --> F
    W["Fixed modality-aware weight configuration"] --> F
    F --> K["Top-k unique Wikipedia articles"]
```

The architecture has three levels:

1. **Representation:** sparse lexical terms, dense passage and parent embeddings, local visual descriptors and global image embeddings.
2. **Retrieval and aggregation:** each expert scores its native retrieval units and returns a ranked list of unique article IDs.
3. **Decision:** WRRF combines article ranks without comparing raw BM25, cosine or descriptor-matching scores across experts.

We support text-only, image-only and combined queries. This is a narrower scope than general-purpose multimodal retrieval as defined by UniIR [R12] or VISTA [R13]: we always return articles, not arbitrary text or image evidence items. The proposed system does not directly learn cross-modal alignment or model token-to-patch interactions. For combined queries, the interaction between modalities occurs through their common article IDs.

## 4. Offline corpus representation and indexing

Let $d$ denote an article, $C_d$ its set of child passages and $I_d$ its set of associated images. All retrievers share a canonical `article_id`; child passages and images additionally have their own identifiers. Images linked to several articles must retain all valid associations.

```mermaid
flowchart TD
    A["Wikipedia corpus"] --> DOC["Article ID, title and full body"]
    A --> LINK["Article-image association table"]
    A --> IMG["Unique corpus images"]
    DOC --> B["Existing BM25 index"]
    DOC --> C["200-token passages; 40-token overlap"]
    C --> G["Frozen BGE-small encoder"]
    G --> GI["Passage vectors + parent IDs"]
    DOC --> P["Title, introduction, headings and body"]
    P --> Q["Frozen Qwen3 embedding encoder"]
    Q --> QI["Parent vectors + article IDs"]
    IMG --> R["Existing RootSIFT descriptors"]
    IMG --> D["Frozen DINOv2 encoder"]
    D --> DI["Image vectors + image IDs"]
    LINK --> META["Canonical article mapping"]
    B --> STORE["Versioned retrieval artifacts"]
    GI --> STORE
    QI --> STORE
    R --> STORE
    DI --> STORE
    META --> STORE
```

BM25 and RootSIFT artifacts are reported as already stored by the team. Before reuse, verify corpus coverage, article and image ID mappings, preprocessing and compatibility with the evaluation dataset. The precise current index implementations were not available for inspection in this proposal.

The remaining indexes are produced once by running pretrained encoders in inference mode. Store model revision, tokenizer/processor revision, preprocessing configuration, dataset fingerprint, ID mapping and vector dimensions with each artifact. Corpus representations may be generated for all searchable articles, including answers to held-out queries: the corpus is the search space, not the labelled training set.

## 5. Text retrieval

### 5.1. BM25: lexical article retrieval

Reuse the existing BM25 index. The intended representation is the full article text, including its title where already indexed. Verify whether the stored index satisfies that specification before changing it.

For query $q$ and article $d$:

$$
S_B(q,d)=\sum_{t\in q}\operatorname{IDF}(t)
\frac{f(t,d)(k_1+1)}{f(t,d)+k_1(1-b+b|d|/\operatorname{avgdl})}.
$$

The exact IDF convention, tokenisation and parameter defaults should match the existing implementation and be recorded. Rank articles in descending BM25 score. Avoid returning arbitrary zero-match articles as evidence.

**Rationale.** BM25 models lexical relevance using term frequency, document frequency and document-length normalisation [R4]. It is effective for rare entities, names and specialised terms, and provides a strong out-of-domain reference [R5]. Lexical and dense signals capture different aspects of relevance [R6].

**Limitations.** Word-based BM25 is sensitive to spelling errors and vocabulary mismatch. BGE and Qwen provide complementary semantic retrieval, but are not guaranteed to handle all typos either. Character n-gram retrieval, title-specific fields and conservative spelling correction are optional ablations, not required components of the initial design.

### 5.2. BGE: local semantic passage retrieval

Use `BAAI/bge-small-en-v1.5` [R14], the lightweight encoder family used in the ML6 pipeline. Each passage is represented by a 384-dimensional dense vector.

| Setting | Initial specification |
| --- | --- |
| Model | BAAI/bge-small-en-v1.5 |
| Maximum input | 512 tokens, including special tokens |
| Passage window | 200 BGE tokenizer tokens |
| Overlap | 40 tokens (stride 160) |
| Passage content | Article text, with title/section context when available |
| Pooling | Model-recommended CLS representation |
| Query formatting | Model-recommended retrieval instruction; no query instruction on passages |
| Normalisation | L2 |
| Similarity | Cosine (inner product after normalisation) |
| Encoder parameters | Frozen |

Include the title and section prefix within the model's context limit; do not silently truncate the main passage. Every passage retains its parent `article_id`. Process the full body rather than stopping at the introduction.

For a text query $q_t$, obtain the BGE query vector and each child vector:

$$
\mathbf e_q^G=\operatorname{norm}(E_G(q_t)),\qquad
\mathbf e_c^G=\operatorname{norm}(E_G(c)).
$$

The article score is the maximum child similarity:

$$
S_G(q_t,d)=\max_{c\in C_d}(\mathbf e_q^G)^\top\mathbf e_c^G.
$$

**Rationale.** BGE-M3 [R2] motivates retrieval across different lengths and granularities. The chosen BGE-small checkpoint is not BGE-M3: we use its dense embeddings only, with the supplied model card [R14] for checkpoint-specific settings. ColBERT [R15] provides additional motivation for preserving fine-grained evidence and deferring some matching decisions until retrieval time. Our maximum over passage embeddings is not ColBERT's token-level MaxSim mechanism.

The 200/40 window and maximum aggregation are inherited ML6 design choices, not values established by the literature for Wikipedia. Overlap mitigates artificial boundary effects; maximum aggregation captures the hypothesis that one relevant passage can identify an article. A long article, however, has more opportunities for a spurious maximum. Top-passage averaging or length-aware aggregation may be examined later if error analysis warrants it.

### 5.3. Qwen3: global semantic parent retrieval

Use `Qwen/Qwen3-Embedding-0.6B` [R3, R16] to represent the article's broader topic. The parent is a separate representation of the article, not the mean of its BGE children.

| Setting | Initial specification |
| --- | --- |
| Model | Qwen3-Embedding-0.6B |
| Embedding size | 1,024 (full native embedding) |
| Supported context | Up to 32,768 tokens |
| Initial practical parent budget | 8,192 tokens, including special tokens |
| Parent input | Title, lead, section headings and article body |
| Pooling | Model-recommended last-token pooling |
| Query instruction | Given a search query, retrieve relevant Wikipedia articles |
| Normalisation / similarity | L2 / cosine |
| Encoder parameters | Frozen |

For articles that fit the budget, encode the complete parent. For longer articles, use a deterministic section-aware coverage policy: retain title, lead and headings, then distribute the remaining token budget across sections in document order. Record the policy and truncation statistics. BGE and BM25 still search the complete article. The 8,192-token budget is a proposed compute-conscious starting point, not the maximum supported by Qwen or an empirically validated optimum.

$$
\mathbf e_q^P=\operatorname{norm}(E_P(q_t)),\qquad
\mathbf e_d^P=\operatorname{norm}(E_P(p_d))
$$

$$
S_P(q_t,d)=(\mathbf e_q^P)^\top\mathbf e_d^P.
$$

```mermaid
flowchart TD
    A["Article: title, lead, sections"] --> P["Parent: article-level context"]
    A --> S1["Section 1"]
    A --> S2["Section 2"]
    A --> S3["Section 3"]
    P --> Q["Qwen parent embedding"]
    S1 --> C1["Overlapping BGE passages"]
    S2 --> C2["Overlapping BGE passages"]
    S3 --> C3["Overlapping BGE passages"]
    C1 --> MX["Best passage match"]
    C2 --> MX
    C3 --> MX
    Q --> PR["Global article rank"]
    MX --> LR["Local article rank"]
    PR --> F["WRRF"]
    LR --> F
```

**Rationale.** The Qwen3 Embedding paper [R3] establishes an embedding family based on foundation models and retrieval-oriented training. Its long input capacity enables broader context than CLIP or BGE-small. Combined with BGE child representations, the parent can help distinguish articles centrally about a query topic from articles containing only one related passage. Multi-granularity retrieval [R2] motivates the hierarchy; the specific cross-model parent–child design is our proposal.

Qwen is not necessarily more accurate on every query. A parent representation can also dilute a small relevant detail, and Qwen adds query latency. We therefore retain the BGE and Qwen rankings separately and evaluate the incremental benefit of the parent branch.

The earlier ML6 BGE-to-Qwen projection is not part of this design. It would require fitting additional parameters and could lose semantic information. Native Qwen query encoding is the appropriate first comparison. Matryoshka dimensionality reduction [R17] may be evaluated later if storage or latency warrants it; full-size vectors are the initial control.

## 6. Image retrieval

### 6.1. RootSIFT: local visual instance retrieval

Reuse the existing RootSIFT descriptors and compatible matching infrastructure. RootSIFT applies L1 normalisation followed by element-wise square root to nonnegative SIFT descriptors [R7, R8]:

$$
\mathbf r=\sqrt{\frac{\mathbf s}{\lVert\mathbf s\rVert_1}}.
$$

Zero-norm descriptors are discarded. The resulting 128-dimensional representation allows Euclidean matching to implement Hellinger-based histogram comparison (up to a constant factor).

RootSIFT focuses on local correspondences rather than only the semantic content of an image. This is particularly relevant when the query is a cropped, rotated or otherwise altered version of an indexed photograph. Rotation and scale tolerance are inherited from SIFT; severe affine distortion, low resolution and noise can still destroy usable correspondences.

**Matching strategy.** Reuse the current matcher and document its similarity function. If it is not already defined, use nearest-neighbour descriptor matching with Lowe's ratio test as the initial reference. A possible bounded match score is the number of unique valid query keypoints matched to a candidate, divided by the number of query keypoints. Reject candidates with no valid matches; ensure query and reference descriptor preprocessing are consistent. A descriptor-based shortlist or FLANN search is appropriate if exhaustive matching is too costly, but its recall must be measured independently of DINOv2. Do not restrict the entire RootSIFT branch to DINOv2's candidate list.

Spatial verification can be used as an optional reranking or filtering experiment inside RootSIFT. It is not a mandatory filter in the initial architecture, since valid correspondences under severe transformations may fail a strict geometric test. It also requires stored keypoint coordinates, which must be verified before use.

### 6.2. Multi-view RootSIFT: original and denoised query

Retain the ML6 strategy of extracting local features from both the original query and a median-filtered view. The initial proposed filter is 3 × 3, applied at query time before RootSIFT extraction; both views search the same stored corpus descriptors.

```mermaid
flowchart TD
    Q["Query image"] --> O["Original"]
    Q --> M["Median filter 3 x 3"]
    O --> S1["RootSIFT descriptors"]
    M --> S2["RootSIFT descriptors"]
    IDX["Stored corpus descriptors"] --> A["Match original"]
    IDX --> B["Match denoised"]
    S1 --> A
    S2 --> B
    A --> V["Maximum comparable score per image"]
    B --> V
    V --> D["Map image IDs to all associated articles"]
    D --> U["Maximum image score per article"]
    U --> R["One unique RootSIFT article ranking"]
```

Let $V(q_i)$ be the two views of image query $q_i$ and $s_R(v,i)$ the matching score between view $v$ and reference image $i$. Use a consistent bounded or otherwise comparable score across views (e.g. unique valid matches divided by valid query keypoints, with a minimum-support rule if validation indicates it is needed). Do not combine unnormalised match counts from views with different keypoint counts without checking comparability.

$$
S_R(q_i,d)=\max_{i\in I_d}\max_{v\in V(q_i)} s_R(v,i).
$$

If a view produces no descriptors, it provides no evidence. If the entire branch has no valid matches, it returns an empty ranking. Multiple views do not receive separate WRRF votes: they constitute one RootSIFT expert.

**Rationale.** Median filtering suppresses isolated extreme pixel values, which can otherwise introduce spurious local gradients under salt-and-pepper noise. Retaining the original avoids committing to preprocessing that might remove genuine features. This is a signal-processing motivation and an ML6-derived design choice, not a result demonstrated in the RootSIFT paper for this particular benchmark. The benefit and filter size require an ablation.

### 6.3. DINOv2: global visual retrieval

Use `facebook/dinov2-small`, a ViT-S/14 DINOv2 checkpoint [R9, R18]. Each image receives a 384-dimensional global embedding from its CLS token.

| Setting | Initial specification |
| --- | --- |
| Model | DINOv2 ViT-S/14 |
| Embedding size | 384 |
| Patch size | 14 × 14 |
| Input | RGB image, checkpoint-compatible resize, crop and normalisation |
| Initial resolution | 224 × 224 model input |
| Representation | Final CLS token; no classification head |
| Normalisation / similarity | L2 / cosine |
| Encoder parameters | Frozen |

The initial DINOv2 branch uses the unfiltered query image. Corpus and query inputs use the same checkpoint-compatible processor. Higher resolution or multi-view DINOv2 may be explored separately if the available source images support it.

$$
\mathbf e_q^D=\operatorname{norm}(E_D(q_i)),\qquad
\mathbf e_i^D=\operatorname{norm}(E_D(i))
$$

$$
S_D(q_i,d)=\max_{i\in I_d}(\mathbf e_q^D)^\top\mathbf e_i^D.
$$

**Rationale.** DINOv2 learns general visual features with self-supervision and is designed to transfer across tasks without fine-tuning [R9]. It does not depend on captions to generate its image representation. The DELG study [R10] demonstrates the utility of combining local and global representations in image search, although DELG's learned representations and retrieval pipeline differ from ours. We use RootSIFT and DINOv2 as separate experts to preserve complementary local and global evidence.

DINOv2 is not guaranteed to withstand severe corruption, and semantic visual similarity can confuse different photographs of the same subject. Conversely, RootSIFT may fail on feature-poor images. Their complementarity is a hypothesis to evaluate, not an assumed ordering of their performance.

XFeat [R19], already in the team's literature list, is an interesting learned local-feature alternative. It is outside the initial architecture because the existing RootSIFT artifacts should be reused and evaluated first.

## 7. Article-level retrieval and candidate selection

Each expert returns up to $L$ **unique articles**, not $L$ raw chunks or images. The initial proposed depth is $L=100$ articles per expert. The retrieval depth is independent of the final evaluation cutoff (10).

For BGE and DINOv2, use exact inner-product search over L2-normalised embeddings with FAISS `IndexFlatIP` [R20] initially. Qwen uses the same search mechanism in its separate vector space. Obtain each article's maximum similarity over its relevant children or images. A descending scan of exact child/image matches can establish the top $L$ unique article IDs; alternatively score all vectors and reduce by article. If only a limited number of raw items is fetched, over-fetch until enough unique articles are available, or record the resulting approximation. RootSIFT may use an approximate descriptor shortlist, but must preserve a separate candidate-generation path.

An article linked to multiple high-ranking images or passages receives only one rank in each expert. Shared images propagate their score to every associated article; the system must not silently choose just one owner. Missing text or image representations do not create a fictitious match. Resolve ties deterministically (e.g. canonical article ID after descending score) and apply the same tie rules consistently across experiments.

The fusion candidate set is the union:

$$
\mathcal C(q)=\bigcup_{m\in A(q)} R_m(q),
$$

where $A(q)$ is the set of experts associated with available modalities and $R_m(q)$ is the unique-article list from expert $m$.

**Why article-level fusion?** The ground truth is an article ID. Fusing at passage or image level would give articles with many indexed objects repeated opportunities to vote, and would mix retrieval-unit identities across experts. Maximum aggregation aligns the decision unit with the evaluation task, although its residual bias toward articles with many children should be investigated.

## 8. Weighted reciprocal rank fusion

### 8.1. Definition

We use WRRF as the only cross-expert fusion mechanism in the initial model. Cormack et al. (2009; [R11]) introduced the unweighted RRF method. Our weighted, modality-aware extension follows the previous ML6 architecture and is a project design choice. It does not require the raw scores from different experts to share a scale or a probabilistic interpretation.

Let $r_m(q,d)$ be the one-based rank of article $d$ in expert $m$'s list. Define:

$$
\phi_m(q,d)=
\begin{cases}
\dfrac{1}{\kappa+r_m(q,d)}, & d\in R_m(q),\\
0, & d\notin R_m(q).
\end{cases}
$$

The final score is:

$$
\boxed{S(q,d)=\sum_{m\in A(q)}w_m(q)\,\phi_m(q,d)}
$$

where $w_m(q)\geq0$ and $\sum_{m\in A(q)}w_m(q)=1$. Rank the candidate union in descending $S(q,d)$ and return the first $K$ distinct article IDs. The fused score is a rank-based relevance signal, not a calibrated relevance probability.

### 8.2. Modality-aware static weights

Use a text weight vector $\boldsymbol\alpha=(\alpha_B,\alpha_G,\alpha_P)$ and an image weight vector $\boldsymbol\beta=(\beta_R,\beta_D)$, each nonnegative and summing to one. Define a fixed multimodal text budget $\lambda\in[0,1]$.

$$
T(q,d)=\alpha_B\phi_B+\alpha_G\phi_G+\alpha_P\phi_P,
\qquad
V(q,d)=\beta_R\phi_R+\beta_D\phi_D.
$$

$$
S(q,d)=
\begin{cases}
T(q,d), & \text{text only},\\
V(q,d), & \text{image only},\\
\lambda T(q,d)+(1-\lambda)V(q,d), & \text{text and image}.
\end{cases}
$$

This is one WRRF calculation over the original expert ranks, expressed hierarchically to make modality budgets explicit. We **do not** rerank text and image branches and then apply RRF a second time; that would be a different fusion algorithm. No learned gate estimates $\lambda$ at inference. The available modalities determine which static weights are used, not the corruption level or benchmark condition.

| Query type | BM25 | BGE | Qwen | RootSIFT | DINOv2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text only | $\alpha_B$ | $\alpha_G$ | $\alpha_P$ | 0 | 0 |
| Image only | 0 | 0 | 0 | $\beta_R$ | $\beta_D$ |
| Combined | $\lambda\alpha_B$ | $\lambda\alpha_G$ | $\lambda\alpha_P$ | $(1-\lambda)\beta_R$ | $(1-\lambda)\beta_D$ |

Start with $\boldsymbol\alpha=(1/3,1/3,1/3)$, $\boldsymbol\beta=(1/2,1/2)$ and $\lambda=0.5$. This assigns equal budget to text and image for combined queries, avoiding an arbitrary 60:40 preference merely because there are three text retrievers and two image retrievers. The five experts are not all equally weighted in this particular combined-query control; a flat equal-expert control can also be reported.

If an expert returns an empty ranking, its contribution is zero. We can retain the configured weights (the initial policy), since renormalising the weights of all remaining experts by one common factor does not change the order for that query. If no expert returns candidates, return no results and score the query as a miss. For a missing input modality, use the corresponding unimodal formula. A processing error is logged separately from a valid no-match result.

### 8.3. Why rank-based fusion?

BM25 scores depend on corpus statistics; dense scores are cosine similarities; RootSIFT scores describe local correspondences. Numerical equality across these scales does not imply equal evidential strength. RRF bypasses direct cross-score calibration and is computationally inexpensive [R11]. Weighted fusion allows us to privilege retrievers that perform better on the validation benchmark.

The smoothing constant $\kappa$ controls the contribution of rank. A small value accentuates the very top of each list, which is attractive for MRR. The original RRF paper used $\kappa=60$; our ML6 work motivates starting at $\kappa=2$. Neither is guaranteed optimal for this dataset. Bruch et al. [R6] found RRF sensitive to its parameters and reported advantages for convex score fusion in their text retrieval experiments. This motivates validating the RRF hyperparameters and reporting limitations, rather than assuming RRF is universally superior.

### 8.4. Worked example

Suppose a combined query yields the following ranks. All values and weights below are illustrative and are **not** fitted results.

| Article | BM25 | BGE | Qwen | RootSIFT | DINOv2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eiffel Tower | 3 | 2 | 4 | 1 | 1 |
| Paris | 1 | 1 | 2 | 15 | 4 |
| Tokyo Tower | 8 | 5 | 7 | 2 | 2 |
| France | 2 | 3 | 1 | 20 | 8 |

For $\kappa=2$ and weights $(0.10,0.20,0.10,0.45,0.15)$, the Eiffel Tower obtains:

$$
S=\frac{0.10}{2+3}+\frac{0.20}{2+2}+\frac{0.10}{2+4}+\frac{0.45}{2+1}+\frac{0.15}{2+1}=0.2867.
$$

| Final rank | Article | WRRF score |
| ---: | --- | ---: |
| 1 | Eiffel Tower | 0.2867 |
| 2 | Tokyo Tower | 0.1997 |
| 3 | Paris | 0.1765 |
| 4 | France | 0.1338 |

```mermaid
flowchart LR
    B["BM25 rank 3"] --> W["WRRF, kappa = 2"]
    G["BGE rank 2"] --> W
    P["Qwen rank 4"] --> W
    R["RootSIFT rank 1"] --> W
    D["DINOv2 rank 1"] --> W
    W --> E["Eiffel Tower: 0.2867"]
```

The image evidence helps distinguish the correct article from topically related text matches. However, static weights cannot react to a confidently wrong visual result or a severely corrupted query. This is an explicit limitation of the selected architecture; no adaptive confidence or regression component is implied by the diagram.

### 8.5. Weight selection without encoder training

The only fitted quantities in the optimised WRRF version are the fusion hyperparameters: $\boldsymbol\alpha$, $\boldsymbol\beta$, $\lambda$ and $\kappa$. Select these by optimising MRR@10 on labelled validation queries, never on test queries. This is supervised hyperparameter selection, but not gradient-based neural training.

A practical initial search is:

| Parameter | Proposed search space |
| --- | --- |
| $\kappa$ | 2, 5, 10, 20, 60 (shared across experts) |
| $\boldsymbol\alpha$ | Three-dimensional simplex; 0.1 grid, include equal weights |
| $\boldsymbol\beta$ | Two-dimensional simplex; 0.1 grid |
| $\lambda$ | 0, 0.1, …, 1 |
| $L$ | Start at 100; check candidate recall and profile 50/100/200 before changing |

For each candidate $\kappa$, first select text weights on text-only validation queries and image weights on image-only validation queries; then select $\lambda$ on combined validation queries using those weights. Choose the resulting configuration by overall validation MRR@10. This staged search reduces the number of free choices relative to exhaustive joint optimisation. It may miss the joint optimum, so a small neighbourhood search around the selected configuration is an optional prespecified experiment. Break validation ties deterministically, favouring weights closer to the equal-modality configuration and then a prespecified parameter ordering.

The unimodal validation subsets are small (20 text-only queries in a 10% validation split), so restrict search complexity, report weight variability across folds, and compare against the untuned control. Do not assign separate weights for individual corruption levels: that would exploit benchmark labels not available to the system at inference. Zero weights are permitted during optimisation; a consistently zero-weight expert may be removed in a separately measured reduced architecture.

```mermaid
flowchart TD
    C["Frozen corpus indexes"] --> E["Run each expert on query inputs"]
    E --> CACHE["Cache per-expert article ranks"]
    CACHE --> V["Validation query ranks and relevance labels"]
    CACHE --> T["Held-out test query ranks"]
    V --> H["Search kappa and modality weights"]
    H --> S["Select configuration by validation MRR@10"]
    S --> F["Freeze selected WRRF configuration"]
    T --> A["Apply frozen configuration"]
    F --> A
    A --> MET["Report held-out metrics"]
```

Cache rankings without using relevance labels. Ground-truth IDs are used only for validation selection and subsequent metric computation. With frozen encoders, there is no need to run the encoders again for each candidate weight configuration.

## 9. Training and computational requirements

| Component | Required work | Project-specific model training? |
| --- | --- | --- |
| BM25 | Validate/reuse stored index | No |
| RootSIFT | Validate/reuse stored descriptors; query-time matching | No |
| BGE-small | Generate passage and query embeddings | No |
| Qwen3 | Generate parent and query embeddings | No |
| DINOv2 | Generate corpus image and query embeddings | No |
| FAISS IndexFlatIP | Build exact-search indexes | No |
| Untuned WRRF | Apply predetermined weights | No |
| Optimised WRRF | Select scalar hyperparameters on validation data | No neural training; label-dependent tuning |

No new neural parameters need to be learned. The initial proposal does not include hard-negative training, projection distillation, regression, LambdaMART or a neural fusion layer. If the course requires new neural parameter training specifically for the group's extension, the team should verify that WRRF with frozen neural encoders meets that requirement before committing to this scope.

For 9,894 articles and 28,198 images, illustrative FP32 vector storage is:

| Representation | Assumed count | Dimension | Approx. storage (decimal MB) |
| --- | ---: | ---: | ---: |
| BGE children | 197,880 (20 per article assumed) | 384 | 303.9 |
| Qwen parents | 9,894 | 1,024 | 40.5 |
| DINOv2 images | 28,198 | 384 | 43.3 |
| **Total** | | | **387.7** |

These are vector-only estimates, excluding metadata, model weights, descriptors, BM25 and index overhead. The actual number of BGE passages depends on the corpus. Exact dense search provides an uncomplicated accuracy control at this scale [R20]; approximate search or lower-dimensional embeddings are only justified after profiling.

RootSIFT may dominate query latency if all reference descriptors are matched exhaustively. Measure candidate-generation recall and matching cost. Qwen adds an independent neural forward pass for text queries, so the latency of the ML6 lightweight configuration should not be assumed to carry over. Corpus encoding, search, fusion and end-to-end inference time should be reported separately.

## 10. Evaluation protocol

### 10.1. Comparable splits and metrics

Use the existing `univl-dr-wiki-data` query records and the seed-42 manifests produced by `univldr_wiki_finetune.ipynb` (`split.csv` and `cv_folds.csv`). Join by `record_id`, not row order. The existing single split is 60% train, 10% validation, 30% test; each CV round has 70% train, 10% validation and 20% test. Because no encoders are trained in HHMR, training records need not be consumed for parameter updates; the designated validation records are used to choose WRRF hyperparameters.

In each CV round, use the prescribed validation partition to tune and the prescribed test partition once for final scoring. Each record is tested in one round. Report mean and standard deviation of fold scores, alongside the pooled out-of-fold metric if desired. Maintain a distinct untuned control with a prespecified configuration. Do not choose the final architecture by repeatedly inspecting held-out test results.

For $N$ queries and first correct article rank $r_j$:

$$
\operatorname{MRR@10}=\frac{1}{N}\sum_{j=1}^N\begin{cases}
1/r_j,&r_j\leq10,\\
0,&\text{otherwise}.
\end{cases}
$$

Use the project's existing article-level metric conventions and report HIT@1/3/5/10 and MRR@3/5/10. Also report candidate recall (whether the correct article occurs anywhere in the union), per-condition results and paired improvements against the corresponding UniVL-DR test predictions. A paired uncertainty analysis should respect source-query grouping if variants are related. For MRR, candidate recall is an upper bound on achievable performance with the same candidate set.

Measure corpus-indexing time, stored artifact size, median/p95 query latency by modality, peak CPU/GPU memory and hardware/configuration. Use the same timing boundaries and hardware when comparing latency where feasible.

### 10.2. Related-query leakage and information-access controls

The existing notebook randomly splits individual record IDs within each condition. It does not group by original image, source query or answer article. If clean, corrupted or misspelled variants share a source across partitions, validation/test results may overstate generalisation to unseen sources. This is a potential risk; the raw query records must be inspected to establish whether it occurs.

Use the original splits for direct comparison, and if feasible add a grouped evaluation in which all variants of a source query/image are kept together (use source IDs or verified provenance; group by article as a stricter alternative). Re-evaluate the fine-tuned baseline under that same grouped protocol before claiming a fair grouped improvement. Frozen corpus indexes still include the complete searchable corpus.

The proposed system uses the full article body, whereas the baseline uses truncated article text. This is an intended retrieval-system improvement, but it confounds information access with representation/fusion quality. Report the full-corpus system comparison and, if feasible, an additional control where UniVL-DR indexes multiple 77-token-compatible passages from the full article. Document image resolution and preprocessing differences too, especially whether stored RootSIFT features used higher-resolution originals than the reference corpus.

### 10.3. Ablations

The following experiments isolate the value of each architectural decision. Use validation results for development and reserve held-out results for the prespecified final comparison. All hybrid experiments aggregate to unique articles before fusion. For untuned ablations distribute the modality budget equally over available experts; for tuned ablations reselect weights on validation only under the same search policy.

| ID | Architecture | Question addressed |
| --- | --- | --- |
| E0 | Fine-tuned UniVL-DR | Existing benchmark to outperform |
| E1 | BM25 + original-view RootSIFT | How strong is the classical baseline? |
| E2 | E1 + BGE passages | Does local semantic text retrieval improve robustness? |
| E3 | E2 + Qwen parents | Does global topical context add value beyond child passages? |
| E4 | E3 + median-view RootSIFT | Does denoising improve transformed-image retrieval? |
| E5 | E4 + DINOv2 | Do global visual features complement local matching? |
| E6 | E5 + optimised WRRF | Do fitted weights improve upon prespecified fusion? |

In addition, evaluate BM25, BGE, Qwen, RootSIFT and DINOv2 independently on their applicable modalities, and perform leave-one-expert-out ablations on the complete architecture to distinguish component utility from insertion-order effects. For a standalone unimodal expert, combined queries may be evaluated using only the applicable input as a clearly labelled diagnostic.

The primary success criterion is an improvement over the reported fine-tuned UniVL-DR MRR@10 (86.04% CV; 85.21% on the matching single test split). An overall MRR@10 above 90% is a proposed stretch objective, not a predicted or observed result. Pay particular attention to regressions on clean images and improvements on corrupted images and text with typos.

## 11. Testable hypotheses and literature mapping

| Hypothesis | Expected mechanism | Relevant literature | Evidence needed |
| --- | --- | --- | --- |
| H1: BM25 + BGE improves text retrieval | Lexical specificity plus semantic similarity | [R2], [R4], [R5], [R6], [R14] | Text and typo MRR; standalone comparisons |
| H2: Qwen parents complement BGE children | Global topical context plus local factual relevance | [R2], [R3], [R15] | E2 vs E3; long-article error analysis |
| H3: Multi-view RootSIFT improves robustness | Preserve local structure; suppress impulsive noise | [R7], [R8]; ML6 preprocessing choice | E3 vs E4; corrupted-image performance |
| H4: DINOv2 complements RootSIFT | Global learned visual features plus local correspondence | [R9], [R10] | E4 vs E5; failure overlap and candidate recall |
| H5: Optimised WRRF improves ranking | Different experts contribute unequal predictive evidence | [R6], [R11] | E5 vs E6; held-out metrics and fold stability |
| H6: Frozen hybrid retrieval can outperform fine-tuned UniVL-DR | Retrieval specialisation and full-corpus access without encoder updates | [R1], [R2], [R3], [R9], [R12], [R13] | Matched splits and information-access controls |

The novelty of the project is the evaluation of this particular combination and its trade-offs, not the invention of BM25, RootSIFT, BGE, Qwen, DINOv2 or RRF. UniIR and VISTA motivate the multimodal task; our solution deliberately avoids their learned unified-representation designs. ColBERTv2, ModernBERT, SigLIP and BLIP-2 are relevant alternative directions but are not necessary for the initial architecture. Adding them would increase experimental complexity without a demonstrated need.

## 12. Initial configuration at a glance

| Expert | Retrieval unit | Representation | Article aggregation |
| --- | --- | --- | --- |
| BM25 | Article | Sparse lexical score | Direct |
| BGE-small | Passage | 384D dense; 200/40 token windows | Maximum cosine similarity |
| Qwen3-Embedding-0.6B | Parent article | 1,024D dense; initial 8,192-token budget | Direct |
| RootSIFT | Image | 128D local descriptors; original and median views | Maximum comparable match score |
| DINOv2 ViT-S/14 | Image | 384D global CLS embedding | Maximum cosine similarity |

**Fusion:** article-level WRRF, with modality budgets and fixed validation-selected weights. Initial $\kappa=2$, $L=100$ unique articles per expert, $K=10$ for the primary metric. All pretrained parameters remain frozen. No additional learned decision layer is required.

**Unresolved decisions before implementation:** verify the stored BM25 and RootSIFT artifact formats, exact local matching score and reference-image resolution; pin checkpoint revisions; confirm the course's training requirement; agree on the parent context budget, validation search protocol and grouped evaluation with the team. Specific hyperparameters, model variants and targets in this proposal are starting choices rather than experimentally established optima.

## 13. References

### Project materials

- `replication_report.md`, Sections 2.2–2.3 and Tables 1–5: reference architecture, corpus and benchmark results.
- `wiki_eval.ipynb`: Wikipedia adaptation, document truncation, query representation and article-level evaluation.
- `univldr_wiki_finetune.ipynb`: fine-tuning, condition-stratified split and CV manifest generation.
- `wiki_data_kaggle.ipynb`: query packaging and expected condition counts.
- `literature_search.md`: supplied research bibliography.
- Previous ML6 architecture discussions: BM25 + BGE, overlapping passages, Qwen parents, local visual matching, median preprocessing and WRRF. Historical configurations motivate the starting choices, but their code and numerical results were not independently reproduced for this document.

### Literature and model documentation

References marked **team list** are included in the supplied literature file. Supplementary sources provide the foundation for BM25, RootSIFT, local–global image search and checkpoint-specific settings. The papers motivate design principles; they do not validate the proposed combined system.

[R1] Liu, Z., Xiong, C., Lv, Y., Liu, Z., & Yu, G. (2023). Universal Vision-Language Dense Retrieval: Learning a Unified Representation Space for Multi-Modal Retrieval. [Paper](https://arxiv.org/abs/2209.00179).

[R2] Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., & Liu, Z. (2024). M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation. ACL. [Paper](https://arxiv.org/abs/2402.03216). **Team list.**

[R3] Zhang, Y., et al. (2025). Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models. [Paper](https://arxiv.org/abs/2506.05176). **Team list.**

[R4] Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval. [DOI](https://doi.org/10.1561/1500000019).

[R5] Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. NeurIPS Datasets and Benchmarks. [Paper](https://arxiv.org/abs/2104.08663).

[R6] Bruch, S., Gai, S., & Ingber, A. (2023 preprint revision). An Analysis of Fusion Functions for Hybrid Retrieval. [Paper](https://arxiv.org/abs/2210.11934).

[R7] Lowe, D. G. (2004). Distinctive Image Features from Scale-Invariant Keypoints. International Journal of Computer Vision, 60, 91–110. [DOI](https://doi.org/10.1023/B:VISI.0000029664.99615.94).

[R8] Arandjelović, R., & Zisserman, A. (2012). Three Things Everyone Should Know to Improve Object Retrieval. CVPR. [Publication](https://robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/).

[R9] Oquab, M., et al. (2023 preprint). DINOv2: Learning Robust Visual Features without Supervision. [Paper](https://arxiv.org/abs/2304.07193). **Team list.**

[R10] Cao, B., Araujo, A., & Sim, J. (2020). Unifying Deep Local and Global Features for Image Search. ECCV. [Publication](https://research.google/pubs/unifying-deep-local-and-global-features-for-image-search/).

[R11] Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR, 758–759. [DOI](https://doi.org/10.1145/1571941.1572114). **Team list.**

[R12] Wei, C., et al. (2024). UniIR: Training and Benchmarking Universal Multimodal Information Retrievers. ECCV. [Paper](https://arxiv.org/abs/2311.17136). **Team list.**

[R13] Zhou, J., Liu, Z., Xiao, S., Zhao, B., & Xiong, Y. (2024). VISTA: Visualized Text Embedding for Universal Multi-Modal Retrieval. ACL. [Paper](https://aclanthology.org/2024.acl-long.175/). **Team list.**

[R14] BAAI. BGE-small-en-v1.5. [Checkpoint and model card](https://huggingface.co/BAAI/bge-small-en-v1.5).

[R15] Khattab, O., & Zaharia, M. (2020). ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT. SIGIR. [DOI](https://doi.org/10.1145/3397271.3401075). **Team list.**

[R16] Qwen Team. Qwen3-Embedding-0.6B. [Checkpoint and model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).

[R17] Kusupati, A., et al. (2022). Matryoshka Representation Learning. NeurIPS. [Paper](https://arxiv.org/abs/2205.13147). **Team list.**

[R18] Meta AI. DINOv2 model card. [Model documentation](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md); [small checkpoint](https://huggingface.co/facebook/dinov2-small).

[R19] Potje, G. A., Cadar, F., Araújo, A., Martins, R., & Nascimento, E. R. (2024). XFeat: Accelerated Features for Lightweight Image Matching. CVPR. [Paper](https://arxiv.org/abs/2404.19174). **Team list.**

[R20] Douze, M., et al. (2024 preprint). The Faiss Library. [Paper](https://arxiv.org/abs/2401.08281). **Team list.**
