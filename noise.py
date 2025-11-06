import numpy as np
from utils import *

class Noise:
    def __init__(self, qubit_idxs, num_qubits, **noise_params):
        self.qubit_idxs = qubit_idxs
        self.num_qubits = num_qubits
        self.noise_params = noise_params
        self.kraus_operators = self.form_kraus_operators()
        
    def __call__(self, rho, *args, **kwds):
        outs = []
        
        for op_chain in self.kraus_operators:
            global_op = get_operator_on_subspace(op_chain, 
                                                 target_indices=self.qubit_idxs, 
                                                 total_qubits=self.num_qubits)
            
            outs.append(global_op @ rho @ adj(global_op))
        
        rho_out = np.sum(np.stack(outs, axis=0), axis=0)
        return rho_out
    
    def form_kraus_operators(self):
        return []
    
    @staticmethod
    def get_noise_type():
        return None
    
class DepolarizingNoiseSingleQubit(Noise):        
    def form_kraus_operators(self):
        p_err = self.noise_params["p_err"]
        
        c0 = np.sqrt((1. - p_err))
        c1 = np.sqrt((p_err / 3.)) 
        
        K1 = c0 * pauli_I()
        K2 = c1 * pauli_X()
        K3 = c1 * pauli_Y()
        K4 = c1 * pauli_Z()
        
        kraus_ops = [[K1], [K2], [K3], [K4]]
         
        return kraus_ops
    
    @staticmethod
    def get_noise_type():
        return "depolarizing_noise_single_qubit"
    
class DepolarizingNoiseTwoQubits(Noise):
    def form_kraus_operators(self):
        p_err = self.noise_params["p_err"]
        kraus_ops = []
        paulis = pauli_ops()
        
        for i in range(len(paulis)):
            for j in range(len(paulis)):
                if i == 0 and j == 0:
                    c = np.sqrt((1. - p_err))
                else: 
                    c = np.sqrt((p_err / 15.)) 
                    
                kraus_ops.append([c * paulis[i], paulis[j]])
                
        return kraus_ops
        
    @staticmethod
    def get_noise_type():
        return "depolarizing_noise_two_qubits"
    
class GeneralizedAmplitudeDamping(Noise):                
    def form_kraus_operators(self):
        tau = self.noise_params["tau"]
        t = self.noise_params["t"]
        
        gamma = 1. - np.exp(-t/tau)
        c = 1. / np.sqrt(2.0)
        
        K1 = c * np.array([[1., 0.], [0., np.sqrt(1. - gamma)]])
        K2 = c * np.array([[0.,  np.sqrt(gamma)], [0., 0.]])
        K3 = c * np.array([[np.sqrt(1. - gamma), 0], [0., 1.]])
        K4 = c * np.array([[0., 0], [np.sqrt(gamma), 0.]])
        
        kraus_ops = [[K1], [K2], [K3], [K4]]
        
        return kraus_ops
    
    @staticmethod
    def get_noise_type():
        return "generalized_amplitude_damping"
    
class PhaseDamping(Noise):        
    def form_kraus_operators(self):
        tau = self.noise_params["tau"]
        t = self.noise_params["t"]
        
        gamma = 1. - np.exp(-t/tau)
        
        K1 = np.array([[1., 0.], [0., np.sqrt(1. - gamma)]])
        K2 = np.array([[0.,  0.], [0., np.sqrt(gamma)]])

        kraus_ops = [[K1], [K2]]
         
        return kraus_ops
    
    @staticmethod
    def get_noise_type():
        return "phase_damping"
    
class Decoherence(Noise):
    def __init__(self, qubit_idxs, num_qubits, t, tau_phase_damping, tau_amplitude_damping):
        self.tau_phase_damping = tau_phase_damping
        self.tau_amplitude_damping = tau_amplitude_damping
        self.t = t
        self.ph_damping_channels = [PhaseDamping([qidx], num_qubits, 
                                                 tau=tau_phase_damping, t=t) for qidx in qubit_idxs]
        
        self.amp_damping_channels = [GeneralizedAmplitudeDamping([qidx], num_qubits, 
                                                                 tau=tau_amplitude_damping, t=t) for qidx in qubit_idxs]
        
    def __call__(self, rho):
        for ch in self.ph_damping_channels:
            rho = ch(rho)
            
        for ch in self.amp_damping_channels:
            rho = ch(rho)
            
        return rho
    
    @staticmethod
    def get_noise_type():
        return "decoherence"