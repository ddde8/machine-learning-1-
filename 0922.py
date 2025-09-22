import numpy as np 

values = np.random.rand(100)
print(values)

weights = np.random.rand(100)
weight_val = np.empty(len(values))
for i in range(len(values)):
    weight_val[i] = weights[i] + values[i]

print(weight_val)