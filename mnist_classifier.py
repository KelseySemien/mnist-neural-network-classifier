# mnist_classifier.py
# Complete MNIST Handwritten Digit Classifier

import tensorflow as tf
tf.compat.v1.disable_eager_execution()  
import numpy as np 
import matplotlib.pyplot as plt
import time

# ============================================
# SECTION 1: LOAD AND PREPARE THE DATA
# ============================================

print("Loading MNIST dataset...")
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Display dataset sizes
print(f"Training data shape: {x_train.shape}")
print(f"Test data shape: {x_test.shape}")

# Flatten the images from 28x28 to 784 pixels
train_images = x_train.reshape(60000, 784)
test_images = x_test.reshape(10000, 784)

# Convert to float32 for better precision
train_images = train_images.astype('float32')
test_images = test_images.astype('float32')

# Normalize pixel values from 0-255 to 0-1
x_train = train_images / 255.0
x_test = test_images / 255.0

# Convert labels to one-hot encoding (e.g., '5' becomes [0,0,0,0,0,1,0,0,0,0])
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)

print(f"Prepared training data shape: {x_train.shape}")
print(f"Prepared test data shape: {x_test.shape}")

# ============================================
# SECTION 2: VISUALIZATION FUNCTION
# ============================================

def display_sample(num):
    """
    Display a sample image from the training set
    """
    # Get the label (find which position has the 1 in one-hot encoding)
    label = y_train[num].argmax(axis=0)
    
    # Reshape the 784 values back to a 28x28 image
    image = x_train[num].reshape([28,28])
    
    # Display the image
    plt.title(f'Sample: {num}  Label: {label}')
    plt.imshow(image, cmap=plt.get_cmap('gray_r'))
    plt.show()
    
    print(f"One-hot encoding for sample {num}: {y_train[num]}")
    print(f"This represents the digit: {label}")

# Display a sample to verify everything works
print("\nDisplaying a sample image...")
display_sample(1234)

# ============================================
# SECTION 3: BUILD THE NEURAL NETWORK
# ============================================

print("\nBuilding the neural network...")

# Set up placeholders for input data
input_images = tf.compat.v1.placeholder(tf.float32, shape=[None, 784])
target_labels = tf.compat.v1.placeholder(tf.float32, shape=[None, 10])

# Define network architecture
hidden_nodes = 512  # You'll experiment with different values

# Layer 1: Input to Hidden Layer
input_weights = tf.Variable(tf.compat.v1.truncated_normal([784, hidden_nodes]))
input_biases = tf.Variable(tf.zeros([hidden_nodes]))

# Layer 2: Hidden to Output Layer
hidden_weights = tf.Variable(tf.compat.v1.truncated_normal([hidden_nodes, 10]))
hidden_biases = tf.Variable(tf.zeros([10]))

# Build the network
input_layer = tf.matmul(input_images, input_weights)
hidden_layer = tf.nn.relu(input_layer + input_biases)
digit_weights = tf.matmul(hidden_layer, hidden_weights) + hidden_biases

print("Network architecture:")
print(f"- Input layer: 784 nodes")
print(f"- Hidden layer: {hidden_nodes} nodes (ReLU activation)")
print(f"- Output layer: 10 nodes (softmax)")

# ============================================
# SECTION 4: SET UP TRAINING
# ============================================

# Define loss function (cross-entropy)
loss_function = tf.reduce_mean(
    tf.nn.softmax_cross_entropy_with_logits(
        logits=digit_weights, 
        labels=target_labels
    )
)

# Set up optimizer (gradient descent)
learning_rate = 0.5  # You'll experiment with different values
optimizer = tf.compat.v1.train.GradientDescentOptimizer(learning_rate).minimize(loss_function)

# Define accuracy metrics
correct_prediction = tf.equal(
    tf.argmax(digit_weights, 1), 
    tf.argmax(target_labels, 1)
)
accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32))

print(f"\nTraining configuration:")
print(f"- Learning rate: {learning_rate}")
print(f"- Hidden nodes: {hidden_nodes}")

# ============================================
# SECTION 5: TRAIN THE NETWORK
# ============================================

print("\nStarting training...")

# Training parameters
EPOCHS = 20
BATCH_SIZE = 100
TRAIN_SIZE, _ = x_train.shape
BATCHES_PER_EPOCH = TRAIN_SIZE // BATCH_SIZE

# Record start time
start_time = time.time()

# Initialize variables
sess = tf.compat.v1.InteractiveSession()
tf.compat.v1.global_variables_initializer().run()

# Training loop
for epoch in range(EPOCHS):
    # Shuffle the data each epoch
    indices = np.random.permutation(TRAIN_SIZE)
    X_shuffled = x_train[indices]
    Y_shuffled = y_train[indices]
    
    # Train on batches
    for batch_num in range(BATCHES_PER_EPOCH):
        start_idx = batch_num * BATCH_SIZE
        end_idx = (batch_num + 1) * BATCH_SIZE
        
        batch_X = X_shuffled[start_idx:end_idx]
        batch_Y = Y_shuffled[start_idx:end_idx]
        
        # Run the optimizer (training step)
        optimizer.run(feed_dict={
            input_images: batch_X, 
            target_labels: batch_Y
        })
    
    # Calculate accuracy on test set after each epoch
    train_accuracy = accuracy.eval(feed_dict={
        input_images: x_test, 
        target_labels: y_test
    })
    
    print(f"Epoch {epoch + 1}/{EPOCHS} - Test Accuracy: {train_accuracy:.4f}")

# Calculate final time
end_time = time.time()
training_time = end_time - start_time

# Final accuracy
final_accuracy = accuracy.eval(feed_dict={
    input_images: x_test, 
    target_labels: y_test
})

print(f"\nTraining complete!")
print(f"Total training time: {training_time:.2f} seconds")
print(f"Final test accuracy: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")

# ============================================
# SECTION 6: ANALYZE MISCLASSIFIED IMAGES
# ============================================

print("\nAnalyzing misclassified images...")

# Get predictions for all test images
predictions = digit_weights.eval(feed_dict={input_images: x_test})
predicted_labels = np.argmax(predictions, axis=1)
true_labels = np.argmax(y_test, axis=1)

# Find misclassified samples
misclassified_indices = np.where(predicted_labels != true_labels)[0]
num_misclassified = len(misclassified_indices)
misclassification_rate = num_misclassified / len(y_test)

print(f"Total test samples: {len(y_test)}")
print(f"Correctly classified: {len(y_test) - num_misclassified}")
print(f"Misclassified: {num_misclassified}")
print(f"Misclassification rate: {misclassification_rate:.4f}")

# Display first 5 misclassified images
if num_misclassified > 0:
    print("\nDisplaying first 5 misclassified images:")
    for i in range(min(5, num_misclassified)):
        idx = misclassified_indices[i]
        image = x_test[idx].reshape([28, 28])
        
        plt.figure()
        plt.title(f"True: {true_labels[idx]}, Predicted: {predicted_labels[idx]}")
        plt.imshow(image, cmap=plt.get_cmap('gray_r'))
        plt.show()
else:
    print("No misclassified images found!")

# ============================================
# SECTION 7: EXPERIMENT FUNCTIONS
# ============================================

def experiment_hidden_neurons(hidden_sizes):
    """
    Test different numbers of hidden neurons
    """
    print("\n" + "="*50)
    print("EXPERIMENT: VARYING HIDDEN NEURONS")
    print("="*50)
    
    results = {}
    
    for hidden_nodes in hidden_sizes:
        print(f"\nTesting with {hidden_nodes} hidden neurons...")
        
        # Rebuild the network
        tf.compat.v1.reset_default_graph()
        
        # Define placeholders
        input_images = tf.compat.v1.placeholder(tf.float32, shape=[None, 784])
        target_labels = tf.compat.v1.placeholder(tf.float32, shape=[None, 10])
        
        # Build network with new hidden size
        input_weights = tf.Variable(tf.compat.v1.truncated_normal([784, hidden_nodes]))
        input_biases = tf.Variable(tf.zeros([hidden_nodes]))
        hidden_weights = tf.Variable(tf.compat.v1.truncated_normal([hidden_nodes, 10]))
        hidden_biases = tf.Variable(tf.zeros([10]))
        
        input_layer = tf.matmul(input_images, input_weights)
        hidden_layer = tf.nn.relu(input_layer + input_biases)
        digit_weights = tf.matmul(hidden_layer, hidden_weights) + hidden_biases
        
        # Loss and optimizer
        loss_function = tf.reduce_mean(
            tf.nn.softmax_cross_entropy_with_logits_v2(logits=digit_weights, labels=target_labels)
        )
        optimizer = tf.compat.v1.train.GradientDescentOptimizer(0.5).minimize(loss_function)
        
        correct_prediction = tf.equal(tf.argmax(digit_weights, 1), tf.argmax(target_labels, 1))
        accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32))
        
        # Train
        sess = tf.compat.v1.InteractiveSession()
        tf.compat.v1.global_variables_initializer().run()
        
        for epoch in range(5):  # Fewer epochs for quick experiments
            indices = np.random.permutation(TRAIN_SIZE)
            X_shuffled = x_train[indices]
            Y_shuffled = y_train[indices]
            
            for batch_num in range(BATCHES_PER_EPOCH):
                start_idx = batch_num * BATCH_SIZE
                end_idx = (batch_num + 1) * BATCH_SIZE
                batch_X = X_shuffled[start_idx:end_idx]
                batch_Y = Y_shuffled[start_idx:end_idx]
                optimizer.run(feed_dict={input_images: batch_X, target_labels: batch_Y})
        
        final_acc = accuracy.eval(feed_dict={input_images: x_test, target_labels: y_test})
        results[hidden_nodes] = final_acc
        print(f"Accuracy with {hidden_nodes} hidden neurons: {final_acc:.4f}")
        sess.close()
    
    return results

def experiment_learning_rates(learning_rates):
    """
    Test different learning rates
    """
    print("\n" + "="*50)
    print("EXPERIMENT: VARYING LEARNING RATES")
    print("="*50)
    
    results = {}
    
    for lr in learning_rates:
        print(f"\nTesting with learning rate {lr}...")
        
        tf.compat.v1.reset_default_graph()
        
        input_images = tf.compat.v1.placeholder(tf.float32, shape=[None, 784])
        target_labels = tf.compat.v1.placeholder(tf.float32, shape=[None, 10])
        
        input_weights = tf.Variable(tf.compat.v1.truncated_normal([784, 512]))
        input_biases = tf.Variable(tf.zeros([512]))
        hidden_weights = tf.Variable(tf.compat.v1.truncated_normal([512, 10]))
        hidden_biases = tf.Variable(tf.zeros([10]))
        
        input_layer = tf.matmul(input_images, input_weights)
        hidden_layer = tf.nn.relu(input_layer + input_biases)
        digit_weights = tf.matmul(hidden_layer, hidden_weights) + hidden_biases
        
        loss_function = tf.reduce_mean(
            tf.nn.softmax_cross_entropy_with_logits_v2(logits=digit_weights, labels=target_labels)
        )
        optimizer = tf.compat.v1.train.GradientDescentOptimizer(lr).minimize(loss_function)
        
        correct_prediction = tf.equal(tf.argmax(digit_weights, 1), tf.argmax(target_labels, 1))
        accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32))
        
        sess = tf.compat.v1.InteractiveSession()
        tf.compat.v1.global_variables_initializer().run()
        
        for epoch in range(5):
            indices = np.random.permutation(TRAIN_SIZE)
            X_shuffled = x_train[indices]
            Y_shuffled = y_train[indices]
            
            for batch_num in range(BATCHES_PER_EPOCH):
                start_idx = batch_num * BATCH_SIZE
                end_idx = (batch_num + 1) * BATCH_SIZE
                batch_X = X_shuffled[start_idx:end_idx]
                batch_Y = Y_shuffled[start_idx:end_idx]
                optimizer.run(feed_dict={input_images: batch_X, target_labels: batch_Y})
        
        final_acc = accuracy.eval(feed_dict={input_images: x_test, target_labels: y_test})
        results[lr] = final_acc
        print(f"Accuracy with learning rate {lr}: {final_acc:.4f}")
        sess.close()
    
    return results

# ============================================
# SECTION 8: RUN THE EXPERIMENTS
# ============================================

print("\n" + "="*50)
print("PROJECT COMPLETE!")
print("="*50)