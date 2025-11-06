import numpy as np 
from copy import deepcopy

def adj(m):
    return np.matrix_transpose(np.conj(m))

def pauli_I():
    return np.eye(2, dtype=complex)

def pauli_X(): 
    return np.array([[0, 1], [1, 0]], dtype=complex)

def pauli_Y(): 
    return np.array([[0, -1j], [1j, 0]], dtype=complex)

def pauli_Z(): return np.array([[1, 0], [0, -1]], dtype=complex)

def pauli_ops():
    return [pauli_I(), pauli_X(), pauli_Y(), pauli_Z()]

def ket_minus():
    return (np.array([[1.], [-1.]]) / np.sqrt(2.))

def ket_plus():
    return (np.array([[1.], [1.]]) / np.sqrt(2.))

def ket_down():
    return np.array([[0.], [1.]])

def ket_up():
    return np.array([[1.], [0.]])

def ket_early():
    return np.array([[0.], [1.]])

def ket_late():
    return np.array([[1.], [0.]])

def rho_minus():
    return (ket_minus() @ adj(ket_minus()))

def rho_plus():
    return (ket_plus() @ adj(ket_plus()))

def rho_down():
    return (ket_down() @ adj(ket_down()))

def rho_up():
    return (ket_up() @ adj(ket_up()))

def projector(ket):

    return ket @ adj(ket)

def plus_projector():
    return projector(ket_plus())

def minus_projector():
    return projector(ket_minus())

def up_projector():
    return projector(ket_up())

def down_projector():
    return projector(ket_down())

def early_projector():
    return projector(ket_early())

def late_projector():
    return projector(ket_late())

def hadamard():
    c = 1. / np.sqrt(2.)
    return c * np.array([[1., 1.], [1., -1.]]) 

def state_outer_product(v):
    return v @ adj(v)

def fuse_operators(tensor_list):
    tensor_list = list(tensor_list)
    tlist = deepcopy(tensor_list)
    reversed_tlist = list(reversed(tlist))
    
    prod = reversed_tlist[0]
    for t in reversed_tlist[1:]:
        prod = np.kron(prod, t)
    
    return prod 

def get_operator_on_subspace(operators, target_indices, total_qubits):
    op_list = [pauli_I()] * total_qubits
    for idx, target_idx in enumerate(target_indices):
        op_list[target_idx] = operators[idx]
    
    return fuse_operators(op_list)

def partial_trace(rho, num_qubits, qubit_idx):
    idxs = np.arange(0, 2**num_qubits)

    idxs_0 = idxs[(idxs >> qubit_idx) & 1 == 0]
    idxs_1 = idxs[(idxs >> qubit_idx) & 1 == 1]
    
    rho_col_split_0 = rho[idxs_0, :]
    rho_col_split_1 = rho[idxs_1, :]
    
    rho_00 = rho_col_split_0[:, idxs_0]
    rho_11 = rho_col_split_1[:, idxs_1]
    
    rho_traced = rho_00 + rho_11
    
    return rho_traced
