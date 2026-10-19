import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model('VGG_16.keras')
image_paths = ['test_almond_image.jpg', 'cashew.png', 'pistachio.png']

for path in image_paths:
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))

    x = img.astype('float32')[None, ...]

    probs = model.predict(x)
    print(probs, probs.argmax(axis=1))
