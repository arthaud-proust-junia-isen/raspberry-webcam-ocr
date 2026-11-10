# From https://www.kaggle.com/code/hojjatk/read-mnist-dataset

#
# Verify Reading Dataset via MnistDataloader class
#
import random
import matplotlib.pyplot as plt
from os.path import join, dirname, abspath

from MnistDataLoader import MnistDataloader

#
# Set file paths based on added MNIST Datasets
#
input_path = dirname(abspath(__file__))
training_images_filepath = join(input_path, '../data/mnist/train-images-idx3-ubyte')
training_labels_filepath = join(input_path, '../data/mnist/train-labels-idx1-ubyte')
test_images_filepath = join(input_path, '../data/mnist/t10k-images-idx3-ubyte')
test_labels_filepath = join(input_path, '../data/mnist/t10k-labels-idx1-ubyte')

#
# Helper function to show a list of images with their relating titles
#
def show_images(images, title_texts):
    cols = 5
    rows = int(len(images)/cols) + 1
    plt.figure(figsize=(30,20))
    index = 1    
    for x in zip(images, title_texts):        
        image = x[0]        
        title_text = x[1]
        plt.subplot(rows, cols, index)        
        plt.imshow(image, cmap=plt.cm.gray)
        if (title_text != ''):
            plt.title(title_text, fontsize = 15);        
        index += 1

#
# Load MINST dataset
#
mnist_dataloader = MnistDataloader(training_images_filepath, training_labels_filepath, test_images_filepath, test_labels_filepath)
(x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()

#
# Show some random training and test images 
#
images_2_show = []
titles_2_show = []
for i in range(0, 10):
    r = random.randrange(len(x_train))
    images_2_show.append(x_train[r])
    titles_2_show.append('training image [' + str(r) + '] = ' + str(y_train[r]))    

for i in range(0, 5):
    r = random.randrange(len(x_test))
    images_2_show.append(x_test[r])        
    titles_2_show.append('test image [' + str(r) + '] = ' + str(y_test[r]))    

show_images(images_2_show, titles_2_show)
plt.show()
