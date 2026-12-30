The shapes are of MACE-MP 0a medium.

```
num_n = 10
num_k = 128
num_z = 89
```

## Weights

For $t = 0$, there's no $m$, so Eq. (12) is essentially just $\sum W h$.
But what's $h^(- 1)$? It's atom species one hot (see the Deep Dive notebook, $\delta_{z z_i}$)

```
node_embedding.linear.weight [num_z*num_k]
```

These are $W^{( t )}_{z_i k L , \tilde{k}}$ in Eq. (12):

```
interactions.0.skip_tp.weight [num_z*num_k*num_k]
interactions.1.skip_tp.weight [num_z*num_k*num_k]
```

These are $W^{( t )}_{k \tilde{k} l_2}$ in Eq. (8):

```
interactions.0.linear_up.weight [num_k*num_k]
interactions.1.linear_up.weight [2*num_k*num_k]
```

These are R's MLP weights:

```
interactions.0.conv_tp_weights.layer0.weight [num_n, 64]`
interactions.0.conv_tp_weights.layer1.weight [64, 64]`
interactions.0.conv_tp_weights.layer2.weight [64, 64]`
interactions.0.conv_tp_weights.layer3.weight [64, 4*num_k]`

interactions.1.conv_tp_weights.layer0.weight [num_n, 64]`
interactions.1.conv_tp_weights.layer1.weight [64, 64]`
interactions.1.conv_tp_weights.layer2.weight [64, 64]`
interactions.1.conv_tp_weights.layer3.weight [64, 10*num_k]`
```

$w^{( t )}_{k \tilde{k} l_\xi}$ in the paper (maybe eta is missed) ($W^{( s )}_{k \tilde{k} \eta_i l_3}$ in the notebook):

```
interactions.0.linear.weight [4*num_k*num_k]
interactions.1.linear.weight [10*num_k*num_k]
```


These are $W^{( t )}_{z_i k L , \eta_\nu}$ in Eq. (11):

```
products.0.symmetric_contractions.contractions.0.weight.max [num_z, 23, num_k]
products.0.symmetric_contractions.contractions.0.weight.0   [num_z, 4, num_k]
products.0.symmetric_contractions.contractions.0.weight.1   [num_z, 1, num_k]

products.0.symmetric_contractions.contractions.1.weight.max [num_z, 51, num_k]
products.0.symmetric_contractions.contractions.1.weight.0   [num_z, 6, num_k]
products.0.symmetric_contractions.contractions.1.weight.1   [num_z, 1, num_k]

products.1.symmetric_contractions.contractions.0.weight.max [num_z, 23, num_k]
products.1.symmetric_contractions.contractions.0.weight.0   [num_z, 4, num_k]
products.1.symmetric_contractions.contractions.0.weight.1   [num_z, 1, num_k]
```

These are $W^{( t )}_{z_i k L , \eta_\nu}$ in Eq. (11).

```
products.0.linear.weight [2*num_k*num_k]
products.1.linear.weight [num_k*num_k]
```

This is $W^{( t )}_{\mathrm{readout} , \tilde{k}}$ in Eq. (13):

```
readouts.0.linear.weight [num_k]
```

These are last layer's readout MLP weights:

```
readouts.1.linear_1.weight [16*num_k]
readouts.1.linear_2.weight [16]
```
