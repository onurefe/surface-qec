import numpy as np
from copy import deepcopy
from noise import *
from utils import *
from config import *

class Register:
    def __init__(self, 
                 num_qubits,
                 initial_states=[], 
                 initialization_noise_type=None,
                 initialization_noise_params={},
                 decoherence_noise_params={}):
        self.num_qubits = num_qubits
        self.decoherence_noise_params = decoherence_noise_params
        self._build_density_matrix(initial_states)        
        self._apply_initialization_noise_channels(initialization_noise_type, initialization_noise_params)
        
    def decohere(self, t):
        self._apply_decoherence_channels(t)
        
    def fuse(self, r):
        fused_register = Register(num_qubits = self.num_qubits + r.num_qubits,
                                  decoherence_noise_params = self.decoherence_noise_params)
        
        fused_register.rho = fuse_operators([self.rho, r.rho])
        return fused_register
    
    def normalize(self):
        self.rho = self.rho / np.trace(self.rho)
        
    @staticmethod
    def merge_registers(probabilities, registers):
        merged_reg = deepcopy(registers[0])
        merged_reg.rho = np.zeros_like(merged_reg.rho)
        
        for (reg, p) in zip(registers, probabilities):
            merged_reg.rho = merged_reg.rho + p * reg.rho
        
        merged_reg.rho = merged_reg.rho / np.sum(np.array(probabilities))
        
        return merged_reg
    
    def _build_density_matrix(self, initial_states):
        if len(initial_states) == 0:
            initial_states = [pauli_I()] * self.num_qubits
        
        self.rho = fuse_operators(initial_states)
            
    def _apply_initialization_noise_channels(self, initialization_noise_type, initialization_noise_params):
        noise_channel_ctor = self._parse_noise_channel_ctor(initialization_noise_type)
        
        if noise_channel_ctor is None:
            return 
        
        for i in range(self.num_qubits):
            ch = noise_channel_ctor(qubit_idxs=[i], 
                                    num_qubits=self.num_qubits, 
                                    **initialization_noise_params)
            
            self.rho = ch(self.rho)
    
    def _apply_decoherence_channels(self, t):
        for i in range(self.num_qubits):
            ch = Decoherence(qubit_idxs=[i], 
                             num_qubits=self.num_qubits, 
                             t=t, 
                             **self.decoherence_noise_params)
                        
            self.rho = ch(self.rho)
                        
    def _parse_noise_channel_ctor(self, noise_type):
        noise_channel_ctor = None
        
        ctors = [DepolarizingNoiseSingleQubit, 
                 DepolarizingNoiseTwoQubits,
                 GeneralizedAmplitudeDamping,
                 PhaseDamping,
                 Decoherence]
        
        for ctor in ctors:
            if ctor.get_noise_type() == noise_type:
                noise_channel_ctor = ctor
            
        return noise_channel_ctor