import matplotlib.pyplot as plt
from minisom import MiniSom
import numpy as np
np.random.RandomState(18)
N_points=40
N_neurons=N_points*2
t=np.linspace(0,np.pi*2,N_points)
x=np.cos(t)+(np.random.rand(N_points)-0.5)*0.3
y=np.sin(t)+(np.random.rand(N_points)-0.5)*0.3
som=MiniSom(1,N_neurons,2,sigma=8,learning_rate=0.4,neighborhood_function="gaussian",random_seed=18)
points=np.array([x,y]).T
som.random_weights_init(points)
plt.figure()
for i,iterations in enumerate(range(5,81,5)):
    som.train(points,iterations,random_order=False)
    plt.subplot(4,4,i+1)
    plt.scatter(x,y)
    visit_order=np.argsort([som.winner(p)[1] for p in points])
    visit_order=np.concatenate((visit_order,[visit_order[0]]))
    plt.plot(points[visit_order][:,0],points[visit_order][:,1])
    plt.title('iteration:{i};\nerror:{e:.3f}'.format(i=iterations,e=som.quantization_error(points)))
    plt.xticks([])
    plt.yticks([])
plt.tight_layout()
plt.show()