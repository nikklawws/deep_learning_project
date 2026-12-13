# **Report:** UniVL-DR replication and fine-tuning

## 1\. Introduction

The goal was to first replicate the original model from Liu et al. (2023) that retrieves both texts and images for text queries. The model was trained on the WebQA dataset. It converts queries, texts and images into embeddings, and returns the items whose vectors are closest to the vector of the question. The replication used mostly the original code from the authors with small changes to make it run in our environment. The results of the replication were then compared with the author’s results from the paper. In the next stage we compared how the UniVL-DR model performs on our Wikipedia dataset without any additional training and then we fine-tuned the model and again compared the performance.