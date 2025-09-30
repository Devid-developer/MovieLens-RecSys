"""
NNRecSys.py
Neural Network-based Recommender System for Movie Ratings (MovieLens dataset).
This script implements a simple neural collaborative filtering model using PyTorch to predict movie ratings.
It includes data preprocessing, model definition, training, evaluation, and calculation of ranking metrics.
Main components:
- Data loading and preprocessing (Label Encoding for user and movie IDs)
- PyTorch Dataset and DataLoader for efficient batching
- Neural network model with embedding layers for users and movies
- Training loop with learning rate scheduling and checkpointing
- Evaluation using RMSE, MAE, Precision@k, and Recall@k metrics
Usage:
- Place the MovieLens ratings.csv file in the specified directory.
- Run the script to train and evaluate the recommender model.
Dependencies:
- pandas, numpy, seaborn, matplotlib
- scikit-learn
- torch
Author: [Your Name]
Date: [Date]
"""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn import model_selection, preprocessing, metrics
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import random
from collections import defaultdict

# ------------------------------
# Set up reproducibility and device
# ------------------------------

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ------------------------------
# Load and inspect data
# ------------------------------

df = pd.read_csv('ml-latest-small/ratings.csv')
df.info()
num_users = df.userId.nunique()
num_items = df.movieId.nunique()
df.shape

# ------------------------------
# Define PyTorch Dataset for MovieLens
# ------------------------------

class MovieDataset(Dataset):
    def __init__(self, df):
        self.user_ids = df['userId'].values
        self.item_ids = df['movieId'].values
        self.ratings = df['rating'].values

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return {
            'user_id': torch.tensor(self.user_ids[idx], dtype=torch.long),
            'movie_id': torch.tensor(self.item_ids[idx], dtype=torch.long),
            'rating': torch.tensor(self.ratings[idx], dtype=torch.float)
        }

# ------------------------------
# Define Neural Network Model for Collaborative Filtering
# ------------------------------

class RecSysModel(nn.Module):
    def __init__(self, num_users, num_items, embedding_size=32):
        super().__init__()

        self.user_embedding = nn.Embedding(num_users, embedding_size)
        self.item_embedding = nn.Embedding(num_items, embedding_size)
        self.out = nn.Linear(embedding_size * 2, 1)

        self.fc1 = nn.Linear(embedding_size * 2, 64)
        self.fc2 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(0.4)
        self.relu = nn.ReLU()

    def forward(self, user_id, item_id):
        user_embedded = self.user_embedding(user_id)
        item_embedded = self.item_embedding(item_id)
        #output = self.out(torch.cat([user_embedded, item_embedded], dim=-1))
        #return output.squeeze()
        
        x = torch.cat([user_embedded, item_embedded], dim=-1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x.squeeze()

# ------------------------------
# Label encode user and movie IDs for embedding layers
# ------------------------------

lbl_user = preprocessing.LabelEncoder()
lbl_item = preprocessing.LabelEncoder()
df['userId'] = lbl_user.fit_transform(df['userId'])
df['movieId'] = lbl_item.fit_transform(df['movieId'])

# ------------------------------
# Split data into training and validation sets
# ------------------------------

df_train, df_val = model_selection.train_test_split(df, test_size=0.1, random_state=42, stratify=df.rating.values)

# ------------------------------
# Create PyTorch DataLoaders for batching
# ------------------------------

train_dataset = MovieDataset(df_train)
validation_dataset = MovieDataset(df_val)

train_loader = DataLoader(train_dataset, 
                          batch_size=32, 
                          shuffle=True, 
                          num_workers=2)
       
val_loader = DataLoader(validation_dataset, 
                        batch_size=32, 
                        shuffle=False, 
                        num_workers=2)

# ------------------------------
# Sample a batch to inspect data format
# ------------------------------

dataiter = iter(train_loader)
sample = next(dataiter)
print(sample)

# ------------------------------
# Initialize model, optimizer, scheduler, and loss function
# ------------------------------

model = RecSysModel(num_users, num_items, embedding_size=32).to(device)

optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.9)
loss_func = nn.MSELoss()

# ------------------------------
# Print dataset statistics for sanity check
# ------------------------------

print(len(lbl_user.classes_))
print(len(lbl_item.classes_))
print(df.movieId.max())
print(len(train_dataset))

# ------------------------------
# Training loop with loss tracking and learning rate scheduling
# ------------------------------

epochs = 10
total_loss = 0
plot_steps, print_steps = 20000, 20000
all_losses = [] 
best_val_loss = float('inf')


for epoch in range(epochs):
    model.train()
    step = 0
    total_loss = 0
    for i, data in enumerate(train_loader):
        # Get batch data and move to device
        user_id = data['user_id'].to(device)
        item_id = data['movie_id'].to(device)
        rating = data['rating'].to(device)

        optimizer.zero_grad()  # Reset gradients
        outputs = model(user_id, item_id)  # Forward pass
        loss = loss_func(outputs, rating)  # Compute loss
        loss.backward()  # Backpropagation
        optimizer.step()  # Update weights

        total_loss += loss.item() * len(user_id)  # accumulate total loss weighted by batch size
        step += len(user_id)
        
        # Track average loss for plotting
        if step % plot_steps == 0:
            all_losses.append(total_loss / plot_steps)

        # Print average loss every print_steps samples
        if step % print_steps == 0:
            avg_loss = total_loss / print_steps
            print(f'Epoch [{epoch+1}/{epochs}], Step [{step}], Avg Loss: {avg_loss:.4f}')
            total_loss = 0  # reset for next interval

    scheduler.step()  # Update learning rate

    # ------------------------------
    # Validation loop and model checkpointing
    # ------------------------------
    model.eval()  # Set model to evaluation mode
    val_loss = 0
    with torch.no_grad():
        for data in val_loader:
            # Get validation batch and move to device
            user_id = data['user_id'].to(device)
            item_id = data['movie_id'].to(device)
            rating = data['rating'].to(device)
            outputs = model(user_id, item_id)
            loss = loss_func(outputs, rating)
            val_loss += loss.item() * rating.size(0)  # Accumulate validation loss
    val_loss /= len(validation_dataset)  # Average validation loss
    print(f'Epoch [{epoch+1}/{epochs}] Validation Loss: {val_loss:.4f}')
    # Save model if validation loss improves
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), 'best_model.pt')
        print("Best model saved.")

# ------------------------------
# Evaluation: Compute RMSE and MAE on validation set
# ------------------------------

model.load_state_dict(torch.load('best_model.pt', weights_only=True))  # Load best model
model.eval()  # Set to evaluation mode
preds, targets = [], []
with torch.no_grad():
    for data in val_loader:
        # Get validation batch and move to device
        users = data['user_id'].to(device)
        movies = data['movie_id'].to(device)
        ratings = data['rating'].cpu().numpy()
        outputs = model(users, movies).cpu().numpy()
        preds.extend(outputs)   # Store predictions
        targets.extend(ratings) # Store true ratings
# Calculate RMSE and MAE metrics
rmse = np.sqrt(metrics.mean_squared_error(targets, preds))
mae = metrics.mean_absolute_error(targets, preds)
print(f'Validation RMSE: {rmse:.4f}, MAE: {mae:.4f}')

# ------------------------------
# Compute Precision@k and Recall@k for ranking metrics
# ------------------------------

# Collect predicted and true ratings for each user in the validation set
user_estimates = defaultdict(list)  
with torch.no_grad():
    for data in val_loader:
        users = data['user_id'].to(device)
        movies = data['movie_id'].to(device)
        ratings = data['rating'].cpu().numpy()
        outputs = model(users, movies).cpu().numpy()
        for i in range(len(ratings)):
            user_id = users[i].item()
            movie_id = movies[i].item() 
            pred_rating = outputs[i]  # predicted rating for this user-movie pair
            true_rating = ratings[i]  # actual rating
            user_estimates[user_id].append((pred_rating, true_rating))

# Initialize dictionaries to store precision and recall for each user
precisions = {}
recalls = {}

k = 10          # Top-k recommendations to consider
threshold = 3.5 # Ratings above this are considered "relevant"

# For each user, calculate Precision@k and Recall@k
for uid, user_ratings in user_estimates.items():
    # Sort user ratings by predicted rating in descending order
    user_ratings.sort(key=lambda x: x[0], reverse=True)
    # Number of relevant items for this user
    n_rel = sum((true_r >= threshold) for (_, true_r) in user_ratings)
    # Number of recommended items in top-k that are above threshold
    n_rec_k = sum((est >= threshold) for (est, _) in user_ratings[:k])
    # Number of relevant and recommended items in top-k
    n_rel_and_rec_k = sum(((true_r >= threshold) and (est >= threshold)) 
                          for (est, true_r) in user_ratings[:k])
    # Precision@k: fraction of recommended items in top-k that are relevant
    precisions[uid] = n_rel_and_rec_k / n_rec_k if n_rec_k != 0 else 0
    # Recall@k: fraction of relevant items that are recommended in top-k
    recalls[uid] = n_rel_and_rec_k / n_rel if n_rel != 0 else 0

# Print average Precision@k and Recall@k across all users
print(f'Precision@{k}: {np.mean(list(precisions.values())):.4f}')
print(f'Recall@{k}: {np.mean(list(recalls.values())):.4f}')

# ------------------------------
# Plot training loss over time
# ------------------------------
plt.plot(all_losses)
plt.xlabel('Iterations (x{})'.format(plot_steps))
plt.ylabel('Average Loss')
plt.title('Training Loss Over Time')  
plt.show()
plt.savefig('training_loss.png')
plt.close()
# ------------------------------
# Predictions
# ------------------------------
model.eval()
sample_user_id = torch.tensor([0]).to(device)  # Example user ID
sample_movie_id = torch.tensor([0]).to(device)  # Example movie ID
with torch.no_grad():
    predicted_rating = model(sample_user_id, sample_movie_id).item()
print(f'Predicted rating for user 0 on movie 0: {predicted_rating:.4f}')
# ------------------------------
# top 10 recommendations for a user
user_id = 0  # Example user ID
user_movies = df[df.userId == user_id]['movieId'].values
all_movie_ids = np.arange(num_items)
unseen_movie_ids = np.setdiff1d(all_movie_ids, user_movies) # Movies not rated by user
user_id_tensor = torch.tensor([user_id] * len(unseen_movie_ids)).to(device)
unseen_movie_ids_tensor = torch.tensor(unseen_movie_ids).to(device)
model.eval()
with torch.no_grad():
    predictions = model(user_id_tensor, unseen_movie_ids_tensor).cpu().numpy()
top_10_indices = np.argsort(predictions)[-10:][::-1]
top_10_movie_ids = unseen_movie_ids[top_10_indices]
print(f'Top 10 recommended movie IDs for user {user_id}: {top_10_movie_ids}')
# ------------------------------
