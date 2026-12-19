# Deep Learning Project - "There's layers to this"

## Filip Gawrylczyk, Alice Školoudíková, Nicușor Simionescu

## Summary

The project's focus is creating and testing a new retrieval system for texts and images using a part of a dataset which includes English language Wikipedia articles (Burns et al., 2023). It also aims to replicate the paper by Liu et al. (2023) with the original dataset and test its UniVL-DR model with the Wikipedia dataset and compare it to our model, alongside current Wikipedia search and state-of-the-art Voyage AI.

Our project aims to test whether shared embedding space is necessary for multimodal article retrieval and whether combining separate text and image retrieval techniques will lead to better performance and robustness. 

## Replication

The random selection of articles out of all WikiWeb2M articles can be found here (notebooks/data/download/wikiweb2M_to_google_drive.ipynb).

In order to replicate this project first you will need to generate the same queries and choose the same images as we did. In order to do that, install all dependencies from (test_set_generation/requirements.md) and run the python code in: (test_set_generation/GenerateBenchmark.py), (test_set_generation/GenerateJointBenchmark.py) and (test_set_generation/ReviseBenchmark.py). If you want to simply access the data, all the data is stored inside of https://drive.google.com/drive/u/0/folders/1mm2Ly4GlVcDdwREyMaWXnw9Mx7Ypr8NF

To replicate the paper by Liu et al. (2023), and test UniVL-DR on our own dataset, run all the jupyter notebooks inside of (notebooks/univldr_replication).

To test the Wikipedia search results on our dataset, run (notebooks/wikipedia/wikipedia_search_eval.ipynb).

To test the Voyage AI results on our dataset, run (notebooks/voyage/voyage_wiki_eval.ipynb).

Before constructing our HHMR model, we download BM25 to add to our model (notebooks/data/feature representations/text_retrieval_TFIDF_BM25.ipynb), and rootSIFT (notebooks/data/feature representations/image_retrieval_rootSIFT.ipynb).

We also test how well BGE and DINOv2 do in comparison to our own architecture (notebooks/BGEExperiment.ipynb).

At the end we build and test our own model - HHMR (notebooks/hhmr/04_Hierarchical_Hybrid_Multimodal_Retrieval.ipynb).

HHMR's architecture, ideas and results on our own dataset can be found in (notebooks/hhmr/hybrid_multimodal_architecture.md).

Always set the seed to 42 for proper replication.

## Poster

The poster of general results, and a QR code with a complete reference list can be found in the following image.

<img width="1600" height="1131" alt="image" src="https://github.com/user-attachments/assets/9c6638a8-3153-41a0-8645-aa656ec50225" />


## References

Burns, A., Srinivasan, K., Ainslie, J., Brown, G., Plummer, B., Saenko, K., Ni, J., & Guo, M. (2023). A suite of generative tasks for Multi-Level multimodal webpage understanding. In Conference on Empirical Methods in Natural Language Processing (EMNLP) (pp. 1917–1947). https://doi.org/10.18653/v1/2023.emnlp-main.119

Liu, Z., Xiong, C., Lv, Y., Liu, Z., & Yu, G. (2023). Universal Vision-Language Dense Retrieval: Learning a Unified Representation Space for Multi-Modal Retrieval. In International Conference on Learning Representations. https://doi.org/10.48550/arxiv.2209.00179
