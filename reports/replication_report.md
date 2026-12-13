# **Report:** UniVL-DR replication and fine-tuning

## 1. Introduction

The goal was to first replicate the original model from Liu et al. (2023) that retrieves both texts and images for text queries. The model was trained on the WebQA dataset. It converts queries, texts and images into embeddings, and returns the items whose vectors are closest to the vector of the question. The replication used mostly the original code from the authors with small changes to make it run in our environment. The results of the replication were then compared with the author’s results from the paper. In the next stage we compared how the UniVL-DR model performs on our Wikipedia dataset without any additional training and then we fine-tuned the model and again compared the performance.

## 2. Methods & Results

### 2.1 Replication of UniVL-DR

The authors made their github repo public, therefore we used the original code for the replication, with small changes. First the model replication happens in one notebook (univldr\_replication.ipynb) and in each cell it is indicated from what files of the original repo the code comes from. We also had to add some cells with new code that are labelled as “New” mainly to make the code run in one notebook and our environment settings. 

For the input files we used the author’s process\_data.py code. However the full WebQA image files were very large (about 72 GB, unpacked around 150 GB), which was more than we had available on Colab. So we shrank the images to  224 pixels (JPEG quality 95\) during unpacking to make it feasible to run on Colab. The CLIP resizes the input images to 224 px anyways so this probably did not have any negative effect on the results. Because the data processing depleted all the free computation time available on Colab, we had to switch to Kaggle, which at the end of the day was much better, because we could also store the resulting dataset (around 18GB) there, and the six-hour preparation step could have been run only once. 

We trained both the CLIP-DPR and UniVL-DR models from the original paper. Both of them are based on the architecture from CLIP (ViT-B/32), which is a model from OpenAI with text encoder and image encoder which each output a 512 number embedding. It was trained on images and their captions so the image and the text of the caption get similar vectors, and because images and text share the same vector space, the query can return both the text and an image based on their similarity. The authors first train the CLIP-DPR model, which is fine-tuned CLIP on the WebQA training questions. They train the model with in-batch negatives, which means that within one batch of questions the correct text/images of other queries serve as the wrong answers for the query. They use softmax cross-entropy loss function because it increases the similarity of the correct matches of query and image/text and decreases the similarity of the incorrect matches. The model is then evaluated every 500 steps during training, the best checkpoint is kept and the training stops when the model doesn’t improve anymore. 

In the second stage the authors build UniVL-DR by first using CLIP-DPR model to retrieve the top 100 documents for every training and development query, and they keep the incorrect retrievals as hard negatives, which are documents that are incorrect but the first model found them convincing. The UniVL-DR training starts from the CLIP-DPR checkpoint and compares the query with the correct document and one hard negative image and text. In the table below we compare the results from our replication with the original paper.

**Table 1:** Replication results

| Model | MRR@10 Texts and images |  | MRR@10 Texts only |  | MRR@10 Images only |  |
| ----- | :---: | :---: | :---: | :---: | :---: | :---: |
|  | replication | paper | replication | paper | replication | paper |
| CLIP-DPR | 48.34 | 48.83 | 49.04 | 51.75 | 60.12 | 60.61 |
| UniVL-DR | 60.57 | 62.4 | 57.27 | 60.72 | 65.09 | 65.57 |