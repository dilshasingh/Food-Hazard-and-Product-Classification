# Step 1: Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Step 2: Extract specific files from the zip
import zipfile
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from transformers import BertTokenizer, TFBertModel
import tensorflow as tf
import numpy as np

# Path to the ZIP file in Google Drive
zip_path = '/content/drive/MyDrive/semeval-food-hazard.zip'

# Paths to the specific files inside the ZIP
train_file = 'semeval-food-hazard/food-train.csv'
val_file = 'semeval-food-hazard/food-validation.csv'

# Extract specific files
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extract(train_file, '/content')  # Extract training file
    zip_ref.extract(val_file, '/content')   # Extract validation file

# Define the paths to the extracted files
train_path = '/content/' + train_file
val_path = '/content/' + val_file

# Step 3: Load data
train_data = pd.read_csv(train_path)
val_data = pd.read_csv(val_path)

# Step 4: Define columns
text_col = 'text'
label_cols = ['hazard-category', 'product-category']

# Preprocess training data
def preprocess_data(df, text_col, label_cols):
    texts = df[text_col].values
    labels = df[label_cols].values
    return texts, labels

train_texts, train_labels = preprocess_data(train_data, text_col, label_cols)

# Encode labels
label_encoders = {}
for i, label_col in enumerate(label_cols):
    encoder = LabelEncoder()
    train_labels[:, i] = encoder.fit_transform(train_labels[:, i])
    label_encoders[label_col] = encoder

train_labels = train_labels.astype(int)

# Tokenize texts
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

def tokenize_texts(texts, tokenizer, max_len=128):
    return tokenizer(
        list(texts),
        max_length=max_len,
        padding=True,
        truncation=True,
        return_tensors="tf"
    )

max_len = 128
train_encodings = tokenize_texts(train_texts, tokenizer, max_len)

# Step 5: Create a Multi-task BERT Model
class MultiTaskBERT(tf.keras.Model):
    def __init__(self, bert_model_name, num_hazard_classes, num_product_classes):
        super(MultiTaskBERT, self).__init__()
        self.bert = TFBertModel.from_pretrained(bert_model_name)
        self.hazard_classifier = tf.keras.layers.Dense(num_hazard_classes, activation='softmax', name='hazard_classifier')
        self.product_classifier = tf.keras.layers.Dense(num_product_classes, activation='softmax', name='product_classifier')

    def call(self, inputs):
        bert_output = self.bert(inputs)[1]  # Pooled output from BERT
        hazard_output = self.hazard_classifier(bert_output)
        product_output = self.product_classifier(bert_output)
        return {
            'hazard_classifier': hazard_output,
            'product_classifier': product_output
        }

# Number of unique classes for each label
num_hazard_classes = len(label_encoders['hazard-category'].classes_)
num_product_classes = len(label_encoders['product-category'].classes_)

model = MultiTaskBERT("bert-base-uncased", num_hazard_classes, num_product_classes)

# Step 6: Compute Class Weights
hazard_classes = np.unique(train_labels[:, 0])
hazard_class_weights = compute_class_weight(
    class_weight='balanced',
    classes=hazard_classes,
    y=train_labels[:, 0]
)
hazard_class_weights = tf.constant(hazard_class_weights, dtype=tf.float32)

product_classes = np.unique(train_labels[:, 1])
product_class_weights = compute_class_weight(
    class_weight='balanced',
    classes=product_classes,
    y=train_labels[:, 1]
)
product_class_weights = tf.constant(product_class_weights, dtype=tf.float32)

# Step 7: Custom Loss with Class Weights
def weighted_loss(weights):
    def loss_fn(y_true, y_pred):
        weights_per_sample = tf.gather(weights, tf.cast(y_true, tf.int32))
        loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
        return loss * weights_per_sample
    return loss_fn

losses = {
    'hazard_classifier': weighted_loss(hazard_class_weights),
    'product_classifier': weighted_loss(product_class_weights)
}

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss=losses,
    metrics=['accuracy']
)

# Prepare the dataset for training
train_labels_dict = {
    'hazard_classifier': train_labels[:, 0],
    'product_classifier': train_labels[:, 1]
}

train_dataset = tf.data.Dataset.from_tensor_slices((dict(train_encodings), train_labels_dict)).batch(16)

# Train the model
model.fit(
    train_dataset,
    epochs=8
)

# Step 8: Predict for validation data
val_texts = val_data[text_col].values
val_encodings = tokenize_texts(val_texts, tokenizer, max_len)
val_dataset = tf.data.Dataset.from_tensor_slices(dict(val_encodings)).batch(16)

# Get predictions from the model (output will be a dictionary)
predictions = model.predict(val_dataset)

# Extract the predictions for each classifier
hazard_preds = predictions['hazard_classifier']
product_preds = predictions['product_classifier']

# Decode predictions
decoded_hazard = label_encoders['hazard-category'].inverse_transform(np.argmax(hazard_preds, axis=1))
decoded_product = label_encoders['product-category'].inverse_transform(np.argmax(product_preds, axis=1))

# Create prediction DataFrame
pred_df = pd.DataFrame({
    'index': val_data.index,
    'product-category': decoded_product,
    'hazard-category': decoded_hazard
})

# Save to CSV in Google Drive
output_path = '/content/drive/MyDrive/submission2.csv'
pred_df.to_csv(output_path, index=False)
print(f"Predictions saved to {output_path}")
