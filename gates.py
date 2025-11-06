import numpy as np
from noise import *
from utils import *
from config import *
from register import *
from copy import deepcopy

class Gate:
    def __init__(self, 
                 num_qubits, 
                 qubit_idxs,
                 summands=[],
                 noise_type=None,
                 noise_params={}):
        self.qubit_idxs = qubit_idxs
        self.num_qubits = num_qubits
        self.summands = summands
        self.noise_type = noise_type
        self.noise_params = noise_params
        self._form_noise_channel()
        
    def __call__(self, resource, *args, **kwds):
        ops = []
        
        resource_copy = deepcopy(resource)
        rho = resource_copy.rho
        
        for summand in self.summands:
            op = get_operator_on_subspace(summand, 
                                          target_indices=self.qubit_idxs, 
                                          total_qubits=self.num_qubits)
            
            ops.append(op)
        
        global_op = np.sum(np.stack(ops, axis=0), axis=0)
        rho = global_op @ rho @ adj(global_op)

        if self.noise_channel is not None:
            rho = self.noise_channel(rho)
            
        resource_copy.rho = rho        
        return resource_copy
        
    def _form_noise_channel(self):
        if self.noise_type is None:
            self.noise_channel = None
        else:
            ctors = [DepolarizingNoiseSingleQubit, 
                     DepolarizingNoiseTwoQubits,
                     GeneralizedAmplitudeDamping,
                     PhaseDamping,
                     Decoherence]
            
            noise_channel_ctor = None
            
            for ctor in ctors:
                if ctor.get_noise_type() == self.noise_type:
                    noise_channel_ctor = ctor
            
            if noise_channel_ctor is not None:
                self.noise_channel = noise_channel_ctor(qubit_idxs=self.qubit_idxs, 
                                                        num_qubits=self.num_qubits,
                                                        **self.noise_params)
            else:
                self.noise_channel = None
            
class ControlledNot(Gate):
    def __init__(self, 
                 num_qubits, 
                 qubit_idxs,
                 is_idling=True):
        if is_idling:
            T = LINK_IDLE_DECOHERENCE_TIME_CONSTANT
        else:
            T = LINK_ESTABLISHMENT_DECOHERENCE_TIME_CONSTANT
            
        t_op = CONTROLLED_GATE_OPERATION_TIME
        
        p_err = 1. - np.exp(-t_op / T)
        
        super().__init__(num_qubits=num_qubits, 
                         qubit_idxs=qubit_idxs, 
                         summands=[[up_projector(), pauli_I()], 
                                   [down_projector(), pauli_X()]], 
                         noise_type="depolarizing_noise_two_qubits", 
                         noise_params={"p_err": p_err})
        
class ControlledZ(Gate):
    def __init__(self, 
                 num_qubits, 
                 qubit_idxs,
                 is_idling=True):
        if is_idling:
            T = LINK_IDLE_DECOHERENCE_TIME_CONSTANT
        else:
            T = LINK_ESTABLISHMENT_DECOHERENCE_TIME_CONSTANT
            
        t_op = CONTROLLED_GATE_OPERATION_TIME
        
        p_err = 1. - np.exp(-t_op / T)
        
        super().__init__(num_qubits=num_qubits, 
                         qubit_idxs=qubit_idxs, 
                         summands=[[up_projector(), pauli_I()], 
                                   [down_projector(), pauli_Z()]], 
                         noise_type="depolarizing_noise_two_qubits", 
                         noise_params={"p_err": p_err})
        
class Hadamard(Gate):
    def __init__(self, 
                 num_qubits, 
                 qubit_idxs,
                 is_memory_qubit=True, 
                 is_idling=True):
        if is_idling:
            T = LINK_IDLE_DECOHERENCE_TIME_CONSTANT
        else:
            T = LINK_ESTABLISHMENT_DECOHERENCE_TIME_CONSTANT
            
        if is_memory_qubit:
            t_op = SINGLE_MEMORY_QUBIT_GATE_OPERATION_TIME
        else:
            t_op = SINGLE_COMM_QUBIT_GATE_OPERATION_TIME
        
        t_op = t_op * 0.
        p_err = 1. - np.exp(-t_op / T)
        
        super().__init__(num_qubits=num_qubits, 
                         qubit_idxs=qubit_idxs, 
                         summands=[[hadamard()]], 
                         noise_type="depolarizing_noise_single_qubit", 
                         noise_params={"p_err":p_err})
    
class ZGate(Gate):
    def __init__(self, 
                 num_qubits, 
                 qubit_idxs,
                 is_memory_qubit=True, 
                 is_idling=True):
        if is_idling:
            T = LINK_IDLE_DECOHERENCE_TIME_CONSTANT
        else:
            T = LINK_ESTABLISHMENT_DECOHERENCE_TIME_CONSTANT
            
        if is_memory_qubit:
            t_op = SINGLE_MEMORY_QUBIT_GATE_OPERATION_TIME
        else:
            t_op = SINGLE_COMM_QUBIT_GATE_OPERATION_TIME
        
        p_err = 1. - np.exp(-t_op / T)
        
        super().__init__(num_qubits=num_qubits, 
                         qubit_idxs=qubit_idxs, 
                         summands=[[pauli_Z()]], 
                         noise_type="depolarizing_noise_single_qubit", 
                         noise_params={"p_err":p_err})
