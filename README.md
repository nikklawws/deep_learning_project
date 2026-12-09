# Deep Learning Project - "There's layers to this"

## Filip Gawrylczyk, Alice Školoudíková, Nicușor Simionescu

## Main Idea

The project's focus is creating and testing a new retrieval system for texts and images using a part of a dataset which includes English language Wikipedia articles (Burns et al., 2023). It also aims to replicate the paper by Liu et al. (2023) with the Wikipedia dataset, instead of the original dataset. These results served as a benchmark for our system's performance.

## Replication

The paper by Liu et al. (2023) introduced UniVL-DR, an AI model retrieval model for relevant text and images. Back then retrieval systems searched for images and texts separately in different mathematical spaces, using different embeddings, and combined the results afterward. UniVL-DR instead uses CLIP to convert queries, texts and images into numerical representations carrying meaning called embeddings within a shared mathematical space. It then uses cosine similarity to measure relevance and rank the results.

The paper used two additional new techniques. The first is **modality-balanced hard negative training**, which trains the model using equal numbers of seemingly relevant but incorrect text and image documents, preventing it from favoring one modality - texts or images. The second is **image verbalization**, which uses VinVL to generate additional captions or questions about images, which then helps the model understand their visual content through language.

In the original paper, the UniVL-DR model seemed to be a huge success. On the WebQA dataset, the newly proposed model outperformed the baseline model - CLIP-DPR, as well as all other models tested, such as BM25, BERT-DPR, and VinVL-DPR. 

The replication process involved using the original source code available on GitHub and the Wikipedia dataset (Burns et al., 2023), instead of the WebQA dataset the paper used. We fine-tuned CLIP to establish the CLIP-DPR baseline, and we tweaked the UniVL-DR model for the specific dataset. Following the original experimental methodology, model performance was evaluated using MRR@3, @5, @10 (how high the relevant result appears in the ranking within the first @K results), and HIT@1, @3, @5, @10 (binary metric measuring whether the relevant result appears in @K first results). These metrics are different than the ones used in the paper (Liu et al., 2023). The NDCG and Recall metrics used in the article (Liu et al., 2023) were not useful to us, since any query or image has only one correct result. The smaller number of articles searched through is due to the fact we tried to create a retrieval system for Wikipedia articles - generally users of the internet are more likely to only be willing to check the first couple of searches, before clicking on one of them, and therefore the results are more relevant in practice for Wikipedia users. MRR was paired with HIT as metrics, since if a Wikipedia user searches through five articles, it may sometimes not matter whether the article was second or fifth, while sometimes it might. Therefore, these two metrics can balance each other out.

## Test Set Creation and Generation




## Proposed Model



## Results


## Conclusion


## References

    Burns, A., Srinivasan, K., Ainslie, J., Brown, G., Plummer, B., Saenko, K., Ni, J., & Guo, M. (2023). A suite of generative tasks for Multi-Level multimodal webpage understanding. In Conference on Empirical Methods in Natural Language Processing (EMNLP) (pp. 1917–1947). https://doi.org/10.18653/v1/2023.emnlp-main.119

    Liu, Z., Xiong, C., Lv, Y., Liu, Z., & Yu, G. (2023). Universal Vision-Language Dense Retrieval: Learning a Unified Representation Space for Multi-Modal Retrieval. In International Conference on Learning Representations. https://doi.org/10.48550/arxiv.2209.00179
