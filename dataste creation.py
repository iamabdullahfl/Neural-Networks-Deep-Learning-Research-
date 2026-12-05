import os
from collections import Counter

p = r'D:\5th Semester\Artificial Neural Networks and Deep Learning\Labs\dataset\Image224.csv'
print(round(os.path.getsize(p) / 1e9, 2), 'GB (expected about 8.74)')

bad, total, labels = 0, 0, Counter()
with open(p) as f:
    for line in f:
        label, px = line.rstrip('\n').split(',', 1)
        total += 1
        labels[label] += 1
        if px.count(',') + 1 != 224 * 224 * 3:
            bad += 1
            print('bad row at', total, 'with', px.count(',') + 1, 'values')
print('rows:', total, '| bad rows:', bad)
print(labels)
