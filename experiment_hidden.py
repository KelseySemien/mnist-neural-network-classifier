import tensorflow as tf
tf.compat.v1.disable_eager_execution()
import numpy as np

mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(60000, 784).astype('float32') / 255.0
x_test = x_test.reshape(10000, 784).astype('float32') / 255.0
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)

def test_hidden(hidden_nodes, epochs=10):
    tf.compat.v1.reset_default_graph()
    
    input_images = tf.compat.v1.placeholder(tf.float32, [None, 784])
    target_labels = tf.compat.v1.placeholder(tf.float32, [None, 10])
    
    w1 = tf.Variable(tf.compat.v1.truncated_normal([784, hidden_nodes]))
    b1 = tf.Variable(tf.zeros([hidden_nodes]))
    w2 = tf.Variable(tf.compat.v1.truncated_normal([hidden_nodes, 10]))
    b2 = tf.Variable(tf.zeros([10]))
    
    hidden = tf.nn.relu(tf.matmul(input_images, w1) + b1)
    logits = tf.matmul(hidden, w2) + b2
    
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

print("Hidden Neurons | Accuracy")
print("-" * 30)
for size in [64, 128, 256, 512, 1024]:
    acc = test_hidden(size)
    print(f"{size:<14} | {acc:.4f}")