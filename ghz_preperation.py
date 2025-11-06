import numpy as np
from gates import Gate, ZGate, Hadamard, ControlledNot
from operators import MeasurementOperator
from utils import *
from noise import *
from register import *
from config import *

def compute_reflection_coeffs():
    params = REFLECTION_CAVITY_PARAMETERS
    
    A = params["kc/(kc+kl)"]
    B = params["omega/gamma"] * (1./ params["kc/gamma"]) * params["kc/(kc+kl)"]
    C = params["C1"] / (1 + 2j * (params["delta_1/gamma"] + params["Delta/gamma"]))
    D = params["C1"] / (1 + 2j * (params["delta_1/gamma"]))
    
    r0 = 1 - 2 * A / (1 + 2j * B + 4 * C)  
    r1 = 1 - 2 * A / (1 + 2j * B + 4 * D)
    
    return r0, r1

def optical_detection_povm_operators(num_atoms, eta_det=1.0):
    params = REFLECTION_CAVITY_PARAMETERS
    
    eta_circ = float(params["eta_c"])          # per-pass circulator/switch chain efficiency
    eta_path = eta_circ**num_atoms             # add any splitter/combiner or fiber factors as needed
    eta_eff  = np.clip(eta_path * float(eta_det), 0.0, 1.0)

    # 3) Dark counts per attempt
    p_dark = float(params["P_dk"])             # e.g. 1e-6

    """
    Returns POVM elements [E_plus], [E_minus], [E_fail] as 2x2 numpy arrays
    for the single-photon qubit in the {|0>, |1>} logical basis with
    measurement in the |±> basis.
    """
    I2   = pauli_I()
    Pp   = plus_projector()   # |+><+|
    Pm   = minus_projector()  # |-><-|
    
    # Effective detection probability (includes channel loss)
    eta_eff = max(0.0, min(1.0, eta_eff))
    p_dark  = max(0.0, min(eta_eff, p_dark))  # cap to eta_eff for sanity
    
    E_plus  = (eta_eff - p_dark) * Pp + 0.5 * p_dark * I2
    E_minus = (eta_eff - p_dark) * Pm + 0.5 * p_dark * I2
    E_fail  = I2 - (E_plus + E_minus)

    E_fail = (E_fail + E_fail.conj().T)/2
    w, Vh = np.linalg.eigh(E_fail)
    w = np.clip(w, 0, None)
    E_fail = (Vh * w) @ Vh.conj().T
    
    return E_plus, E_minus, E_fail

def reflection():
    r0, r1 = compute_reflection_coeffs()
    
    return np.array([[r0, 0.], [0., r1]])

def prepare_reflection_ghz_register(num_atoms):
    num_qubits = num_atoms + 1
        
    reg_ph = Register(num_qubits=1, initial_states=[rho_plus()])
    reg_atom = Register(num_qubits=num_atoms, initial_states=[rho_up()]*num_atoms)
    
    reg_sys = reg_ph.fuse(reg_atom)
    
    for atom_idx in range(num_atoms):
        early_reflection_gate = Gate(qubit_idxs=[0, atom_idx+1],
                                     num_qubits=num_qubits,
                                     summands=[[early_projector(), reflection()], 
                                               [late_projector(), pauli_I()]])
        
        late_reflection_gate = Gate(qubit_idxs=[0, atom_idx+1],
                                    num_qubits=num_qubits,
                                    summands=[[up_projector(), reflection()], 
                                              [down_projector(), pauli_I()]])
        
        hadamard = Hadamard(qubit_idxs=[atom_idx+1], 
                            num_qubits=num_qubits,
                            is_memory_qubit=False,
                            is_idling=False)
                    
        reg_sys = early_reflection_gate(reg_sys)
        reg_sys = hadamard(reg_sys)
        reg_sys = late_reflection_gate(reg_sys)
        reg_sys = hadamard(reg_sys)
    
    E_plus, E_minus, E_fail = optical_detection_povm_operators(num_atoms=num_atoms)
    
    # Apply measurement over photon.    
    meas = MeasurementOperator(qubit_idxs = [0],
                               num_qubits=num_qubits, 
                               is_projective=False,
                               projectors=[E_plus, 
                                           E_minus,
                                           E_fail],
                               outcomes=["+", "-", "fail"],
                               use_pauli_string_projectors=False)
    
    outcome_dict = meas(reg_sys)
    
    p_plus_ideal, p_minus_ideal = outcome_dict["+"]["probability"], outcome_dict["-"]["probability"]
    register_plus, register_minus = outcome_dict["+"]["register"], outcome_dict["-"]["register"]
    
    Z = ZGate(qubit_idxs=[0], 
              num_qubits=num_atoms,
              is_idling=False,
              is_memory_qubit=False)

    register_minus_flipped = Z(register_minus)
    register_plus_flipped = Z(register_plus)
    
    p_readout_err = GHZ_PHOTON_READOUT_ERROR
    p_plus_correct = p_plus_ideal * (1. - p_readout_err)
    p_plus_incorrect = p_minus_ideal * p_readout_err
    p_minus_correct = p_minus_ideal * (1. - p_readout_err)
    p_minus_incorrect = p_plus_ideal * p_readout_err
    
    register_ghz = Register.merge_registers([p_plus_correct, p_plus_incorrect, p_minus_correct, p_minus_incorrect], 
                                            [register_plus, register_minus, register_minus_flipped, register_plus_flipped])
    
    ghz_success_probability = np.real(p_plus_ideal + p_minus_ideal)   
    return ghz_success_probability, register_ghz

def compute_ghz_fidelity(num_atoms):
    bu = ket_up()
    bd = ket_down()
    
    ghz_state_term1 = np.kron(np.kron(np.kron(bu, bu), bu), bu)
    ghz_state_term2 = np.kron(np.kron(np.kron(bd, bd), bd), bd)
    ghz_state = np.sqrt(0.5) * (ghz_state_term1 + ghz_state_term2)
    rho_ghz = ghz_state @ adj(ghz_state)
    
    ghz_success_probability, experiment_ghz = prepare_reflection_ghz_register(num_atoms)
    print(ghz_success_probability)
    F = np.trace(rho_ghz @ experiment_ghz.rho)
    return F