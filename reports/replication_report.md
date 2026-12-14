# **Report:** UniVL-DR replication and fine-tuning

## 1. Introduction

The goal was to first replicate the original model from Liu et al. (2023) that retrieves both texts and images for text queries. The model was trained on the WebQA dataset. It converts queries, texts and images into embeddings, and returns the items whose vectors are closest to the vector of the question. The replication used mostly the original code from the authors with small changes to make it run in our environment. The results of the replication were then compared with the author’s results from the paper. In the next stage we compared how the UniVL-DR model performs on our Wikipedia dataset without any additional training and then we fine-tuned the model and again compared the performance.

## 2. Methods & Results

### 2.1 Replication of UniVL-DR

The authors made their github repo public, therefore we used the original code for the replication, with small changes. First the model replication happens in one notebook (univldr\_replication.ipynb) and in each cell it is indicated from what files of the original repo the code comes from. We also had to add some cells with new code that are labelled as “New” mainly to make the code run in one notebook and our environment settings. 

For the input files we used the author’s process\_data.py code. However the full WebQA image files were very large (about 72 GB, unpacked around 150 GB), which was more than we had available on Colab. So we shrank the images to  224 pixels (JPEG quality 95) during unpacking to make it feasible to run on Colab. The CLIP resizes the input images to 224 px anyways so this probably did not have any negative effect on the results. Because the data processing depleted all the free computation time available on Colab, we had to switch to Kaggle, which at the end of the day was much better, because we could also store the resulting dataset (around 18GB) there, and the six-hour preparation step could have been run only once. 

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

**Table 1:** Performance of UniVL-DR on Wikipedia dataset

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

### 2.3 Fine-tuning of UniVL-DR

In the univldr\_wiki\_finetune.ipynb notebook we fine-tuned the UniVL-DR model on our queries. First, we split the 1800 queries randomly into 60% training, 10% validation and 30% test data within each of the 10 query types so the proportion of the corrupted data was the same in every split. Because the original training loop was made for only text queries, we had to again adjust it to our use case by using the model's image encoder and the same CLIP image preprocessing to create queries with image embeddings and for text + image sum of their embeddings as was done before. We kept the same loss function, optimiser and learning rate setting (learning rate 5e-6, batch size 64, at most 20 epochs, and early stopping after five epochs without improvement) as in the paper. Also as in the original paper, in the second stage each query received hard negatives which were taken from the top 100 results of the first non-fine-tuned run of UniVL-DR model, with one wrong text and one wrong image per query. The correct answers of the other questions in the same batch served as additional in-batch negatives. An article can have multiple images so for each query the two of the highest ranked images by the non-fine-tuned model were used as correct answers, and the loss used the better of the two. After every epoch, the model was scored on the validation queries and a new version was kept only if its MRR@10 was higher than that of every earlier version, including the non-fine-tuned model. The results of the fine-tuned model are presented in Table 2 and the differences in performance between the fine-tuned and non-fine-tuned model are presented in Table 3. 

**Table 2:** Performance of fine-tuned UniVL-DR on Wikipedia dataset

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

**Table 3:** Improvement in performance of fine-tuned UniVL-DR compared to the original model

| Condition | HIT@1 | HIT@3 | HIT@5 | HIT@10 | MRR@3 | MRR@5 | MRR@10 |
| ----- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Text | +10.00 | +13.33 | +10.00 | +10.00 | +11.67 | +11.00 | +11.19 |
| Text with typos | +16.67 | +13.34 | +16.67 | +20.00 | +16.11 | +16.94 | +17.32 |
| Image | +1.11 | 0.00 | 0.00 | 0.00 | +0.56 | +0.56 | +0.56 |
| Image, corruption 1 | +3.34 | +3.33 | +3.33 | +1.11 | +3.33 | +3.33 | +3.06 |
| Image, corruption 2 | +24.45 | +11.11 | +8.89 | +7.78 | +18.52 | +18.02 | +17.87 |
| Image, corruption 3 | +14.45 | +16.67 | +22.22 | +16.67 | +15.92 | +17.32 | +16.53 |
| Text + image | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Text with typos + image | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Text + corrupted image | +3.33 | 0.00 | 0.00 | 0.00 | +2.22 | +2.22 | +2.31 |
| Text with typos + corrupted image | +6.67 | +6.66 | +6.66 | −3.34 | +6.67 | +6.67 | +5.35 |
| **All** | **+9.26** | **+7.04** | **+7.59** | **+5.74** | **+8.42** | **+8.59** | **+8.34** |

The best version is from epoch 8, and training stopped after epoch 13. Fine-tuning increased the overall MRR@10 from 76.87 to 85.21 and the largest improvements were for queries with typos (+17.3) and for the two strongest image corruptions (+17.9 and +16.5). The fine-tuning didn’t have any effect on the performance on the queries that the non-fine-tuned model was able to retrieve very well. 

Because there were only 540 test queries we repeated the same experiment also with 5-fold cross-validation since based on the runtime of the first experiment we knew it was computationally feasible. The proportions of the splits had to be changed to fit the 5-folds so we used 70% as training set, 20% as test set and 10% as validation set. In every round the model was fine-tuned again from the same starting checkpoint with the same settings as above. The means and standard deviations of the results are reported in Table 4 for the original model and Table 5 for the fine-tuned model.

**Table 4:** UniVL-DR in 5-fold cross-validation (mean ± standard deviation)

| Condition | HIT@1 | HIT@3 | HIT@5 | HIT@10 | MRR@3 | MRR@5 | MRR@10 |
| ----- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Text | 66.00 ± 15.57 | 73.00 ± 10.95 | 76.00 ± 8.22 | 80.00 ± 6.12 | 68.83 ± 13.80 | 69.53 ± 13.16 | 70.04 ± 12.80 |
| Text with typos | 45.00 ± 12.75 | 56.00 ± 12.94 | 62.00 ± 10.37 | 65.00 ± 11.73 | 50.17 ± 12.82 | 51.42 ± 11.96 | 51.89 ± 12.20 |
| Image | 97.33 ± 2.53 | 99.33 ± 0.91 | 99.33 ± 0.91 | 99.67 ± 0.75 | 98.22 ± 1.60 | 98.22 ± 1.60 | 98.26 ± 1.59 |
| Image, corruption 1 | 76.33 ± 4.15 | 83.00 ± 3.21 | 85.66 ± 2.53 | 90.00 ± 3.12 | 79.33 ± 3.13 | 79.92 ± 3.00 | 80.51 ± 2.99 |
| Image, corruption 2 | 57.67 ± 5.08 | 70.33 ± 3.98 | 73.67 ± 5.06 | 77.00 ± 5.45 | 63.17 ± 4.32 | 63.92 ± 4.50 | 64.38 ± 4.55 |
| Image, corruption 3 | 45.00 ± 6.77 | 54.67 ± 9.08 | 59.67 ± 8.45 | 67.00 ± 7.58 | 49.00 ± 7.51 | 50.17 ± 7.36 | 51.14 ± 7.22 |
| Text + image | 99.00 ± 2.24 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 99.33 ± 1.49 | 99.33 ± 1.49 | 99.33 ± 1.49 |
| Text with typos + image | 98.00 ± 2.74 | 99.00 ± 2.24 | 99.00 ± 2.24 | 100.00 ± 0.00 | 98.50 ± 2.24 | 98.50 ± 2.24 | 98.67 ± 1.92 |
| Text + corrupted image | 73.00 ± 13.96 | 80.00 ± 7.91 | 82.00 ± 8.37 | 86.00 ± 5.48 | 76.00 ± 10.31 | 76.50 ± 10.07 | 77.06 ± 9.47 |
| Text with typos + corrupted image | 80.00 ± 6.12 | 84.00 ± 4.18 | 85.00 ± 5.00 | 89.00 ± 2.24 | 81.83 ± 4.80 | 82.08 ± 4.82 | 82.62 ± 4.36 |
| **All** | **71.67 ± 2.83** | **78.56 ± 2.76** | **81.05 ± 2.28** | **84.50 ± 2.31** | **74.66 ± 2.72** | **75.22 ± 2.60** | **75.69 ± 2.57** |

**Table 5:** Fine-tuned UniVL-DR in 5-fold cross-validation (mean ± standard deviation)

| Condition | HIT@1 | HIT@3 | HIT@5 | HIT@10 | MRR@3 | MRR@5 | MRR@10 |
| ----- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Text | 76.00 ± 11.94 | 81.00 ± 8.22 | 85.00 ± 7.07 | 91.00 ± 5.48 | 78.17 ± 9.58 | 79.07 ± 9.33 | 79.89 ± 9.15 |
| Text with typos | 59.00 ± 10.84 | 72.00 ± 4.47 | 75.00 ± 3.54 | 79.00 ± 4.18 | 65.00 ± 7.52 | 65.75 ± 6.91 | 66.19 ± 7.25 |
| Image | 99.67 ± 0.75 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 99.83 ± 0.37 | 99.83 ± 0.37 | 99.83 ± 0.37 |
| Image, corruption 1 | 86.67 ± 2.88 | 91.67 ± 1.67 | 93.00 ± 2.47 | 95.00 ± 2.04 | 88.89 ± 2.12 | 89.21 ± 2.30 | 89.49 ± 2.19 |
| Image, corruption 2 | 77.66 ± 4.80 | 86.67 ± 2.64 | 88.66 ± 3.61 | 90.33 ± 2.47 | 81.61 ± 3.51 | 82.09 ± 3.22 | 82.32 ± 3.05 |
| Image, corruption 3 | 66.00 ± 7.23 | 77.67 ± 7.96 | 79.33 ± 8.13 | 82.33 ± 6.30 | 71.28 ± 7.13 | 71.66 ± 7.06 | 72.10 ± 6.87 |
| Text + image | 99.00 ± 2.24 | 99.00 ± 2.24 | 100.00 ± 0.00 | 100.00 ± 0.00 | 99.00 ± 2.24 | 99.25 ± 1.68 | 99.25 ± 1.68 |
| Text with typos + image | 97.00 ± 2.74 | 99.00 ± 2.24 | 99.00 ± 2.24 | 100.00 ± 0.00 | 97.83 ± 2.17 | 97.83 ± 2.17 | 98.00 ± 1.92 |
| Text + corrupted image | 83.00 ± 5.70 | 87.00 ± 4.47 | 90.00 ± 6.12 | 92.00 ± 5.70 | 84.50 ± 4.70 | 85.15 ± 5.24 | 85.38 ± 5.09 |
| Text with typos + corrupted image | 85.00 ± 9.35 | 92.00 ± 2.74 | 93.00 ± 2.74 | 96.00 ± 2.24 | 88.17 ± 5.93 | 88.42 ± 5.47 | 88.77 ± 5.42 |
| **All** | **82.72 ± 1.93** | **88.78 ± 1.74** | **90.28 ± 1.37** | **92.28 ± 1.25** | **85.42 ± 1.78** | **85.77 ± 1.62** | **86.04 ± 1.63** |

The fine-tuning improved the MRR@10 from M \= 75.69 (SD \= 2.57) to M \= 86.04 (SD \= 1.63) so the main conclusion stays the same. Also the largest improvement still comes from corrupted images and text with typos, which was the main issue targeted by the fine-tuning. For queries with both a clean text and an image the change was close to zero. The text queries vary much more between folds compared to only image queries mainly because each fold contains only 20 questions of each as the sample of only text queries is generally smaller.