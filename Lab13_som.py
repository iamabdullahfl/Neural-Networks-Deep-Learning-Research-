import matplotlib.pyplot as plt
from minisom import MiniSom
from keras.datasets import mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(x_train.shape[0],-1)
x_train= x_train/255
x_train=x_train[:1000]
y_train = y_train[:1000]
som_width=30
som_height=30
input_len=x_train.shape[1]
som=MiniSom(som_width, som_height, input_len,sigma=3,learning_rate=0.5,neighborhood_function='triangle',activation_distance='euclidean',topology='rectangular',sigma_decay_function='linear_decay_to_one',decay_function='linear_decay_to_zero',random_seed=35)
som.pca_weights_init(x_train)
N_iter=1000
som.train_random(x_train,N_iter,verbose=True)
plt.figure(figsize=(30,30))
plt.pcolor(som.distance_map().T,cmap='gist_yarg')
plt.colorbar()
winner_counts={}
for i,x in enumerate(x_train):
    winner=som.winner(x)
    if winner not in winner_counts:
        winner_counts[winner]={}
    digit=y_train[i]
    winner_counts[winner][digit]=winner_counts[winner].get(digit,0)+1
for winner_coords,counts in winner_counts.items():
    most_frequent_digit=max(counts,key=counts.get)
    plt.text(winner_coords[0]+0.5,winner_coords[1]+0.5,str(most_frequent_digit),color='red',fontsize=10,ha='center',va='center')
plt.title('Distribution of winners')
plt.show()