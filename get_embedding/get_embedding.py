import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

model_path = "./models/layerskip-llama2-7b"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", torch_dtype=torch.float16)

# Token embedding 矩阵
embedding_matrix = model.model.embed_tokens.weight.data.cpu()
print(embedding_matrix.shape)  # [vocab_size, hidden_dim]


# 3. 选取一些常见词进行聚类可视化
words = ["love", "like", "movie", "film", "boring", "bad", "great", "excellent", "terrible", "awful", "funny", "romantic", "sad", "hate"]
token_ids = [tokenizer.convert_tokens_to_ids(tokenizer.tokenize(w))[0] for w in words]
embeddings = embedding_matrix[token_ids].cpu().float()

# 4. 降维 (t-SNE)
tsne = TSNE(n_components=2, random_state=42, perplexity=5)
embeddings_2d = tsne.fit_transform(embeddings)

# 5. 可视化
plt.figure(figsize=(8, 6))
plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1])

for i, word in enumerate(words):
    plt.annotate(word, (embeddings_2d[i, 0], embeddings_2d[i, 1]))

plt.title("t-SNE Visualization of Token Embeddings from LayerSkip LLaMA-2 7B")
plt.savefig("embedding_tsne.png")