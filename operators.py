from register import Register
from copy import deepcopy
import numpy as np
from utils import *
from numpy import expand_dims as edims
from scipy.linalg import sqrtm

class PauliOperator:
    def __init__(self, 
                 qubit_idxs, 
                 num_qubits,
                 pauli_strings=[[]],
                 weights=[]):
        self.qubit_idxs = qubit_idxs
        self.num_qubits = num_qubits
        self.pauli_strings = pauli_strings
        self.weights = weights
        
    def __call__(self, register:Register, *args, **kwds):
        summands = []
        
        for ps in self.pauli_strings:
            op = self._form_pauli_string_operator(ps)
            summands.append(op @ register.rho @ adj(op))
        
        w = edims(edims(np.array(self.weights), axis=-1), axis=-1) 
        rho_result = np.sum(w * np.stack(summands, axis=0), axis=0)

        register_clone = deepcopy(register)
        register_clone.rho = rho_result
        
        return register_clone
    
    def _form_pauli_string_operator(self, pauli_string):
        pauli_op_dict = {"I":pauli_I(), "X":pauli_X(), "Y":pauli_Y(), "Z":pauli_Z()}
        
        local_op_list = []
        for label in pauli_string:
            local_op_list.append(pauli_op_dict[label])
            
        return get_operator_on_subspace(local_op_list, 
                                        target_indices=self.qubit_idxs, 
                                        total_qubits=self.num_qubits)

class MeasurementOperator:
    def __init__(self, 
                 qubit_idxs,
                 num_qubits, 
                 use_pauli_string_projectors=True,
                 is_projective=True,
                 projectors=[[]],
                 outcomes=[]):  
        self.qubit_idxs = qubit_idxs
        self.num_qubits = num_qubits
        self.projectors = projectors
        self.outcomes = outcomes
        self.is_projective = is_projective
        self.use_pauli_string_projectors = use_pauli_string_projectors
        
    def __call__(self, register:Register, *args, **kwds):        
        outcome_dict = {}
        for idx, outcome in enumerate(self.outcomes):
            if outcome not in outcome_dict.keys():
                outcome_dict[outcome] = {}
                outcome_dict[outcome]["projectors"] = []

            outcome_dict[outcome]["projectors"].append(self.projectors[idx])
            
        for outcome in outcome_dict.keys():   
            outcome_projector_matrix = self._merge_projectors(outcome_dict[outcome]["projectors"])
            if self.is_projective:
                rho_post_meas = outcome_projector_matrix @ register.rho @ adj(outcome_projector_matrix)
            else:
                sp = sqrtm(outcome_projector_matrix)
                rho_post_meas = sp @ register.rho @ adj(sp)
            
            p = np.trace(rho_post_meas)
             
            rho_post_meas = self._trace_measured_qubits(
                rho_post_meas
            )
            
            post_meas_reg = Register(num_qubits=register.num_qubits - len(self.qubit_idxs))
            post_meas_reg.rho = rho_post_meas / p
            
            outcome_dict[outcome]["probability"] = p
            outcome_dict[outcome]["register"] = post_meas_reg 
                
        return outcome_dict
                        
    def _merge_projectors(self, projectors):
        projector_matrices = []
        for projector in projectors:
            if self.use_pauli_string_projectors:
                m = get_operator_on_subspace(projector, 
                                             target_indices=self.qubit_idxs, 
                                             total_qubits=self.num_qubits)
            else:
                min_qidx = np.min(np.array(self.qubit_idxs))
                max_qidx = np.max(np.array(self.qubit_idxs))
                assert np.shape(projector)[0] == 2**(max_qidx - min_qidx + 1) 
                
                m = fuse_operators([pauli_I()] * min_qidx + [projector] + [pauli_I()] * (self.num_qubits - max_qidx - 1))
                    
            projector_matrices.append(m)
        
        return np.sum(np.stack(projector_matrices, axis=0), axis=0)
        
    def _trace_measured_qubits(self, rho):
        qubit_idxs = deepcopy(self.qubit_idxs)
        qubit_idxs = reversed(sorted(qubit_idxs))
        
        for i, qidx in enumerate(qubit_idxs):
            rho = partial_trace(rho, 
                                num_qubits=self.num_qubits-i, 
                                qubit_idx=qidx)
            
        return rho
    
class ProjectionOperator:
    def __init__(self, 
                 qubit_idxs,
                 num_qubits, 
                 projectors=[[]],
                 outcomes=[]):
        self.qubit_idxs = qubit_idxs
        self.num_qubits = num_qubits
        self.projectors = projectors
        self.outcomes = outcomes
    
    def __call__(self, register:Register, *args, **kwds):        
        outcome_dict = {}
        for idx, outcome in enumerate(self.outcomes):
            if outcome not in outcome_dict.keys():
                outcome_dict[outcome] = {}
                outcome_dict[outcome]["projectors"] = []

            outcome_dict[outcome]["projectors"].append(self.projectors[idx])
            
        for outcome in outcome_dict.keys():   
            outcome_projector_matrix = self._merge_projectors(outcome_dict[outcome]["projectors"])
            rho_post_projection = outcome_projector_matrix @ register.rho @ adj(outcome_projector_matrix)
            
            post_meas_reg = Register(num_qubits=register.num_qubits)
            post_meas_reg.rho = rho_post_projection
            
            outcome_dict[outcome]["register"] = post_meas_reg 
                
        return outcome_dict
                        
    def _merge_projectors(self, projectors):
        projector_matrices = []
        for projector in projectors:
            m = get_operator_on_subspace(projector, 
                                         target_indices=self.qubit_idxs, 
                                         total_qubits=self.num_qubits)
            projector_matrices.append(m)
           
        return np.sum(np.stack(projector_matrices, axis=0), axis=0)