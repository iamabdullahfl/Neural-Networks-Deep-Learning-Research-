import os

from tensorflow_gnn.models.contrastive_losses.tasks_test import graph_tensor

os.environ['TF_USE_LEGACY_KERAS'] = '1'
import tensorflow as tf
from tensorflow.keras import layers
import tensorflow_gnn as tfgnn
print(tf.__version__)
print(tfgnn.__version__)

graph_tensor=tfgnn.GraphTensor.from_pieces(
    context=tfgnn.Context.from_fields(features=
                                        {
                                            "global_feature":tf.constant([0.5],dtype=tf.float32),
                                        }),
    node_sets={
        "nodes":tfgnn.NodeSet.from_fields(
            sizes=[4],
            features={
                "features":tf.constant([[1,0,1],[2,3,3],[1,5,2],[1,9,2]],dtype=tf.float32),
                "labels":tf.constant([1,0,1,0],dtype=tf.int32)
            }
        )
    },
    edge_sets={
        "edges":tfgnn.EdgeSet.from_fields(
            sizes=[10],
            adjacency=tfgnn.Adjacency.from_indices(
                source=("nodes",tf.constant([0,1,2,3,0,1,2,3,0,2],dtype=tf.int32)),
                target=("nodes",tf.constant([1,2,3,0,2,0,1,2,3,0],dtype=tf.int32))
            ),
            features={
                "weight":tf.constant([[0.5],[-1.0],[-3.0],[0.6],[0.8]])
            }

        )
    }
)