import tensorflow as tf
tf.compat.v1.disable_eager_execution()
import numpy as np

mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(60000, 784).astype('float32') / 255.0
x_test = x_test.reshape(10000, 784).astype('float32') / 255.0
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)

def test_layers(num_layers, epochs=10):
    tf.compat.v1.reset_default_graph()
    
    input_images = tf.compat.v1.placeholder(tf.float32, [None, 784])
    target_labels = tf.compat.v1.placeholder(tf.float32, [None, 10])
    
    if num_layers == 1:
        w1 = tf.Variable(tf.compat.v1.truncated_normal([784, 512]))
        b1 = tf.Variable(tf.zeros([512]))
        w2 = tf.Variable(tf.compat.v1.truncated_normal([512, 10]))
        b2 = tf.Variable(tf.zeros([10]))
        hidden = tf.nn.relu(tf.matmul(input_images, w1) + b1)
        logits = tf.matmul(hidden, w2) + b2
    else:
        w1 = tf.Variable(tf.compat.v1.truncated_normal([784, 256]))
        b1 = tf.Variable(tf.zeros([256]))
        w2 = tf.Variable(tf.compat.v1.truncated_normal([256, 128]))
        b2 = tf.Variable(tf.zeros([128]))
        w3 = tf.Variable(tf.compat.v1.truncated_normal([128, 10]))
        b3 = tf.Variable(tf.zeros([10]))
        hidden1 = tf.nn.relu(tf.matmul(input_images, w1) + b1)
        hidden2 = tf.nn.relu(tf.matmul(hidden1, w2) + b2)
        logits = tf.matmul(hidden2, w3) + b3
    
    loss = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(logits=logits, labels=target_labels))
    optimizer = tf.compat.v1.train.GradientDescentOptimizer(0.5).minimize(loss)
    
    correct = tf.equal(tf.argmax(logits, 1), tf.argmax(target_labels, 1))
    accuracy = tf.reduce_mean(tf.cast(correct, tf.float32))
    
    sess = tf.compat.v1.InteractiveSession()
    tf.compat.v1.global_variables_initializer().run()
    
    BATCH_SIZE = 100
    for epoch in range(epochs):
        indices = np.random.permutation(60000)
        for i in range(60000 // BATCH_SIZE):
            batch_X = x_train[indices[i*BATCH_SIZE:(i+1)*BATCH_SIZE]]
            batch_Y = y_train[indices[i*BATCH_SIZE:(i+1)*BATCH_SIZE]]
            optimizer.run(feed_dict={input_images: batch_X, target_labels: batch_Y})
    
    acc = accuracy.eval(feed_dict={input_images: x_test, target_labels: y_test})
    sess.close()
    return acc

print("Layers | Accuracy")
print("-" * 20)
for layers in [1, 2]:
    acc = test_layers(layers)
    print(f"{layers}      | {acc:.4f}")