trainning
```
python ./main.py --mode train --gpu 0 --dataset ft_test

```

## Model Test
* Example 1 (well-trained model)```
python ./main.py --mode test --gpu 0 --dataset ft_new_last

```

* Example 2 (Self-trained model):
```
python ./experiments/airformer/main.py --mode test --gpu 0 --dataset ft_test
```
