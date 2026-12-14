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

### 2.2 Evaluation of UniVL-DR on Wikipedia data

Next we evaluated the performance of the UniVL-DR on our dataset without any modifications to the model. Our dataset contained 9,894 usable Wikipedia articles with 28,198 images and 1,800 queries. There were 10 different conditions of queries: text-only questions, with or without typos, image-only questions, either unchanged or with one, two or three image changes, questions with both text and image, with or without typos and image changes. The dataset was stored in Google Drive and for this evaluation and later fine-tuning it was again uploaded to the Kaggle private dataset so it could be run more easily on Kaggle.

In the wiki\_eval.ipynb notebook we applied the replicated UniVL-DR model to all 1,800 queries. The format of the data in the dataset was adjusted to fit the original study. Because the CLIP reads at most the first 77 tokens, each article was represented only by the first 1000 characters including the title. Also each image was linked with its article by adding title to the caption to match the format of WebQA. Then the dataset was uncoded with the authors’ gen\_embedings.py and with the UniVL-DR model. Because the authors' scripts do not support image queries, a query with only only image was represented by its embedding and query with both was represented by sum of those two embeddings, which was the same as authors used to combine images and their captions. All texts and images were then placed in one search index and for each query the 500 most similar entries were retrieved and then ranked by how well they matched the query. The results are reported in the table below. The HIT@k is the share of questions whose correct article appears among the top k results and the MRR@k is the average of one divided by the rank of the correct article, counted as zero when the article is not among the top k. Generally the more corrupt the text or image was the worse performance the model had which is expected since the model was trained only on completely clean WebQA dataset and CLIP was also trained on clean pairs of captions and images found online. We address this problem in the fine-tuning step.

**Table W:** Zero-shot UniVL-DR on all 1,800 Wikipedia questions

| Condition | Questions | HIT@1 | HIT@3 | HIT@5 | HIT@10 | MRR@3 | MRR@5 | MRR@10 |
| ----- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Text | 100 | 66.00 | 73.00 | 76.00 | 80.00 | 68.83 | 69.53 | 70.04 |
| Text with typos | 100 | 45.00 | 56.00 | 62.00 | 65.00 | 50.17 | 51.42 | 51.89 |
| Image | 300 | 97.33 | 99.33 | 99.33 | 99.67 | 98.22 | 98.22 | 98.26 |
| Image, corruption 1 | 300 | 76.33 | 83.00 | 85.67 | 90.00 | 79.33 | 79.92 | 80.51 |
| Image, corruption 2 | 300 | 57.67 | 70.33 | 73.67 | 77.00 | 63.17 | 63.92 | 64.39 |
| Image, corruption 3 | 300 | 45.00 | 54.67 | 59.67 | 67.00 | 49.00 | 50.17 | 51.14 |
| Text + image | 100 | 99.00 | 100.00 | 100.00 | 100.00 | 99.33 | 99.33 | 99.33 |
| Text with typos + image | 100 | 98.00 | 99.00 | 99.00 | 100.00 | 98.50 | 98.50 | 98.67 |
| Text + corrupted image | 100 | 73.00 | 80.00 | 82.00 | 86.00 | 76.00 | 76.50 | 77.06 |
| Text with typos + corrupted image | 100 | 80.00 | 84.00 | 85.00 | 89.00 | 81.83 | 82.08 | 82.62 |
| **All** | **1,800** | **71.67** | **78.56** | **81.06** | **84.50** | **74.66** | **75.22** | **75.69** |
