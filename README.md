# Deep Learning Project - "There's layers to this"

## Filip Gawrylczyk, Alice Školoudíková, Nicușor Simionescu

## Summary

The project's focus is creating and testing a new retrieval system for texts and images using a part of a dataset which includes English language Wikipedia articles (Burns et al., 2023). It also aims to replicate the paper by Liu et al. (2023) with the Wikipedia dataset, instead of the original dataset. The results from the paper served as a benchmark for our system's performance.

## Data

### Dataset

We used a Wikipedia dataset (Burns et al., 2023), which contains 2 million English Wikipedia articles, with all their text and images. We used a randomized subset of 50,000 articles and their corresponding images, due to computational constraints. 

### Test Set Creation and Generation

With copilot, we generated 2500 text queries - short sentences or questions, which then one Wikipedia article should have an answer inside of.

We generated 2500 text queries, with typos - random writing mistakes, in order for the model to learn to correctly answer queries with common human typing mistakes.

We selected 2500 random images from the dataset - each one should be inside of one of the Wikipedia articles.

We randomly disturbed 8000 random images from the dataset, changing them with random data corruption techniques: rotation, mirroring, flipping, cropping, scaling, greyscale, salt and pepper corruption. Out of these 2000 images were disturbed with 1 technique, 2000 with 2 techniques, another 2000 with 3 techniques and 2000 with 4 or more techniques. The relevant answer to these images should be the article that contains the image. These images were generated in order to test whether the models learned to understand what the images contain, instead of only memorizing images.

We generated 2500 sets of queries with selected images from the same articles. This was done in order to find out a benchmark for a combined search of a query and an image at once.

We generated 2500 sets of queries with selected images from the same articles. A typo was added to each query and each image was randomly disturbed with 2 techniques. This was done to see the performance of combined text-image searches with imperfections to find out how impartial the model is to them.

## Liu et al.'s (2023) UniVL-DR

### Short Article Summary

The paper by Liu et al. (2023) introduced UniVL-DR, an AI model retrieval model for relevant text and images. Back then retrieval systems searched for images and texts separately in different mathematical spaces, using different embeddings, and combined the results afterward. UniVL-DR instead uses CLIP to convert queries, texts and images into numerical representations carrying meaning called embeddings within a shared mathematical space. It then uses cosine similarity to measure relevance and rank the results.

The paper used two new additional techniques. The first is **modality-balanced hard negative training**, which trains the model using equal numbers of seemingly relevant but incorrect text and image documents, preventing it from favoring one modality - texts or images. The second is **image verbalization**, which uses VinVL to generate additional captions or questions about images, which then helps the model understand their visual content through language.

In the original paper, the UniVL-DR model seemed to be a huge success. On the WebQA dataset, the newly proposed model outperformed the baseline model - CLIP-DPR, as well as all other models tested, such as BM25, BERT-DPR, and VinVL-DPR.


### Replication and Evaluation

The replication process involved using the original source code available on GitHub and the Wikipedia dataset (Burns et al., 2023), instead of the WebQA dataset the paper used. We fine-tuned CLIP to establish the CLIP-DPR baseline, and we tweaked the UniVL-DR model for the specific dataset. 

Additionally the BM25 model, and the BGE model were used to compare with our own model.

Model performance was evaluated using MRR@3, and MRR@10 (how high the relevant result appears in the ranking within the first @K results), and HIT@1 (binary metric measuring whether the relevant result appears in @K first results, HIT@1 is equal to MRR@1, so it can also be thought of as such). These metrics are different than the ones used in the paper (Liu et al., 2023). The NDCG and Recall metrics used in the article (Liu et al., 2023) were not useful to us, since any query or image has only one correct result in our dataset. The smaller number of articles searched through (MRR@3 and MRR@10, instead of MRR@20) is due to the fact we tried to create a retrieval system for Wikipedia articles - generally users of the internet are more likely to only be willing to check the first couple of searches, before clicking on one of them, and therefore the results are more relevant in practice for Wikipedia users. MRR was paired with HIT@1 metric, in order to find out accuracy of the first result.

## Search Speed Comparison

We also wanted to improve the speed of a Wikipedia search. In order to compare it with our model, we used a Wikipedia API. Currently, Wikipedia only allows text searches, and therefore we compared the speed only to our model's text-only searches.

## Proposed Model

The model was tested with several different parameters, such as batch size, layer number, learning rate, epochs, embeddings in order to find the best fitting deep learning architecture for our problem. Model training datasets were split into training sets and validation sets, and lastly evaluated using the generated test sets.

### Text Search
UniVL-DR did not explore combining multiple specialized embedding spaces, token-level matching, and adaptive reranking within a single retrieval pipeline. This can be achieved through BGE, projected Qwen embeddings, ColBERT, and selective ModernBERT reranking, potentially improving retrieval accuracy while limiting computational costs. 

### Image Search
The existing approaches did not explore combining traditional local image features with learned descriptors and geometric verification. This can be addressed by integrating RootSIFT, RANSAC, and XFeat to improve retrieval robustness against image transformations and degradation.


## Results


## Conclusion


## References

Burns, A., Srinivasan, K., Ainslie, J., Brown, G., Plummer, B., Saenko, K., Ni, J., & Guo, M. (2023). A suite of generative tasks for Multi-Level multimodal webpage understanding. In Conference on Empirical Methods in Natural Language Processing (EMNLP) (pp. 1917–1947). https://doi.org/10.18653/v1/2023.emnlp-main.119

Liu, Z., Xiong, C., Lv, Y., Liu, Z., & Yu, G. (2023). Universal Vision-Language Dense Retrieval: Learning a Unified Representation Space for Multi-Modal Retrieval. In International Conference on Learning Representations. https://doi.org/10.48550/arxiv.2209.00179
