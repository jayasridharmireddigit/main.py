# Code

import pandas as pd

# Load the CSV file into a DataFrame
file_path = '/content/MedicalQuestionAnswering.csv'  
df = pd.read_csv(file_path)

# Remove the "topic" column
if 'topic' in df.columns:
    df = df.drop(columns=['topic'])

# Save the modified DataFrame to a new CSV file
new_file_path = '/content/MedicalQuestionAnswering_no_topic.csv'  # Replace with the desired path for the new file
df.to_csv(new_file_path, index=False)

print(f"File saved without 'topic' column: {new_file_path}")

import pandas as pd
from sklearn.model_selection import train_test_split

# Load the new CSV file into a DataFrame
file_path = '/content/MedicalQuestionAnswering_no_topic.csv'  # Replace with the actual path to your new CSV file
df = pd.read_csv(file_path)

# Check if the "split" column exists
if 'split' in df.columns:
    # Split the DataFrame into train and test based on the "split" column
    train_df = df[df['split'] == 'train']
    test_df = df[df['split'] == 'test']

    # Drop the "split" column from the train and test DataFrames
    train_df = train_df.drop(columns=['split'])
    test_df = test_df.drop(columns=['split'])

    # Save the train and test DataFrames to new CSV files
    train_file_path = '/content/MedicalQuestionAnswering_train.csv'  # Replace with the desired path for the train file
    test_file_path = '/content/MedicalQuestionAnswering_test.csv'    # Replace with the desired path for the test file

    train_df.to_csv(train_file_path, index=False)
    test_df.to_csv(test_file_path, index=False)

    print(f"Train file saved: {train_file_path}")
    print(f"Test file saved: {test_file_path}")

else:
    print("No 'split' column found in the DataFrame.")

train_df

!pip install SentencePiece

import os
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import T5ForConditionalGeneration, T5Tokenizer, AdamW
from sklearn.model_selection import train_test_split
from tqdm.notebook import tqdm

# Load your Q&A dataset into a DataFrame
df = pd.read_csv('/content/MedicalQuestionAnswering_no_topic.csv')

# Split the dataset
train_dataset, test_dataset = train_test_split(df, test_size=0.2, random_state=42)

# Load T5 Pre-trained Model and Tokenizer
model_name = "t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# Tokenize and Prepare Data
def prepare_data(row, max_length=512):
    question = row["Question"]
    answer = row["Answer"]
    input_text = f"question: {question} answer: {answer} </s>"
    inputs = tokenizer(input_text, return_tensors="pt", max_length=max_length, truncation=True, padding='max_length')
    return inputs

# Convert datasets to a list of dictionaries
train_data = [prepare_data(row) for _, row in tqdm(train_dataset.iterrows(), total=len(train_dataset))]

# Extract input_ids and labels
input_ids = torch.stack([example['input_ids'][0] for example in train_data])
labels = input_ids.clone()

# DataLoader
batch_size = 16  # Adjust as needed
train_dataset = TensorDataset(input_ids, labels)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# Fine-tuning
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.train()

optimizer = AdamW(model.parameters(), lr=1e-4)  # Adjust as needed

num_epochs = 3
for epoch in range(num_epochs):
    total_loss = 0
    for batch in train_loader:
        batch = {'input_ids': batch[0].to(device), 'labels': batch[1].to(device)}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    print(f"Epoch: {epoch+1}, Loss: {total_loss/len(train_loader)}")

# Save the fine-tuned model
os.makedirs("fine_tuned_t5_qa", exist_ok=True)
model.save_pretrained("fine_tuned_t5_qa")
tokenizer.save_pretrained("fine_tuned_t5_qa")

# use the Finetuned model for Q&A Tasks on Medical Domain
from transformers import T5ForConditionalGeneration, T5Tokenizer

# Load the fine-tuned model and tokenizer
model_name = "fine_tuned_t5_qa"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# Prepare a question
question = " What Causes iron defficiency Anemia ?"

# Format the question for T5
input_text = f"question: {question} </s>"

# Tokenize the input text
inputs = tokenizer(input_text, return_tensors="pt")

# Generate an answer
outputs = model.generate(inputs['input_ids'], num_beams=4, max_length=512, early_stopping=True)

# Decode the output
answer = tokenizer.decode(outputs[0])

print(answer)