# 1D

# fold all positions into lattice.
# If lattice=1.0 and positions==[0.0, 1.3], then turn positions to [0.0, 0.3].
#
# initialize pairs: tuple of (list-of-selected-i list-of-selected-j list-of-h list-of-k list-of-l)
# for each pairs (i,j):
#     v := bold(r)_j - bold(r)_i + h bold(a) + k bold(b) + l bold(c)
#     find out all possible h, k, l \in ZZ where |v| <= r_max
#
#     if not (i==j and h==k==l==0):
#         push (i, j, h, k, l) to pairs


def f(cutoff, lattice, positions):
    pass


def test(cutoff, lattice, positions, exp_i_list, exp_j_list, exp_h_list):
    i_list, j_list, h_list = f(cutoff, lattice, positions)

    assert i_list == exp_i_list
    assert j_list == exp_j_list
    assert h_list == exp_h_list


test(
    0.5, 1.0, [0.0],
    [],
    [],
    [],
)

test(
    1.5, 1.0, [0.0],
    [ 0, 0],
    [ 0, 0],
    [-1, 1],
)

test(
    1.5, 1.0, [0.1],
    [ 0, 0],
    [ 0, 0],
    [-1, 1],
)
