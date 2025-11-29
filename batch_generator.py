"""
(C) Copyright IBM Corporation 2018

All rights reserved. This program and the accompanying materials
are made available under the terms of the Eclipse Public License v1.0
which accompanies this distribution, and is available at
http://www.eclipse.org/legal/epl-v10.html
"""


import tensorflow as tf
import numpy as np
from collections import defaultdict
# Add this helper class to your script
class BatchGenerator:
    def __init__(self, X, y, batch_size):
        self.X = X
        self.y = y
        self.dataset_x = X  # Add for BAGAN compatibility
        self.dataset_y = y  # Add for BAGAN compatibility
        self.batch_size = batch_size
        self.num_samples = X.shape[0]
        self.indices = np.arange(self.num_samples)
        self.num_batches = int(np.ceil(self.num_samples / float(self.batch_size)))
        self.current_batch = 0
        self.per_class_ids = defaultdict(list)
        for i in range(self.num_samples):
            self.per_class_ids[y[i]].append(i)

    def next_batch(self):
        start = self.current_batch * self.batch_size
        end = min((self.current_batch + 1) * self.batch_size, self.num_samples)
        batch_indices = self.indices[start:end]
        
        self.current_batch += 1
        if self.current_batch >= self.num_batches:
            self.current_batch = 0 # Reset for next epoch
            np.random.shuffle(self.indices)
            
        return self.X[batch_indices], self.y[batch_indices]

    def get_class_probability(self):
        return np.array([len(self.per_class_ids[c]) for c in sorted(self.per_class_ids)]) / float(self.num_samples)

    def get_samples_for_class(self, class_id, n_samples):
        class_indices = np.random.choice(self.per_class_ids[class_id], n_samples, replace=False)
        return self.X[class_indices]

    def get_num_samples(self):
        return self.num_samples

    def reset(self):
        """Reset the batch generator to start from the beginning"""
        self.current_batch = 0
        np.random.shuffle(self.indices)