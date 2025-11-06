import numpy as np
import pandas as pd
from gates import Hadamard, ControlledZ
from operators import PauliOperator, MeasurementOperator
from ghz_preperation import prepare_reflection_ghz_register
from utils import *
from noise import *
from register import *

def are_choi_states_orthogonal(choi_state_a, choi_state_b, eps=1e-7):
    return np.abs(np.trace(choi_state_a.rho @ choi_state_b.rho)) < eps
        
def normalize_probabilities(probabilities):
    return probabilities / np.sum(probabilities)

def ghz_minus_state(num_comm_qubits):
    psi = fuse_operators([ket_up()]*num_comm_qubits) - fuse_operators([ket_down()] * num_comm_qubits)
    psi = psi / np.sqrt(2.)
    return psi @ adj(psi)
    
def ghz_plus_state(num_comm_qubits):
    psi = fuse_operators([ket_up()]*num_comm_qubits) + fuse_operators([ket_down()] * num_comm_qubits)
    psi = psi / np.sqrt(2.)
    return psi @ adj(psi)

def form_pauli_strings(num_data_qubits):
    pauli_strings = []
    
    for code in range(4**num_data_qubits):
        bit_string = format(code, 'b').zfill(2*num_data_qubits)
        pauli_strings.append([])
        
        for place in range(0, num_data_qubits):
            if bit_string[2*place: 2*place+2] == "00":
                pauli_strings[code].append("I")
            elif bit_string[2*place: 2*place+2] == "01":
                pauli_strings[code].append("X")
            elif bit_string[2*place: 2*place+2] == "10":
                pauli_strings[code].append("Y")
            elif bit_string[2*place: 2*place+2] == "11":
                pauli_strings[code].append("Z")
            else:
                raise ValueError("ERROR!!!")
    
    return pauli_strings

def form_maximally_entangled_input_state(num_data_qubits):
    d = 2**num_data_qubits
    dim = d**2
    
    me_input_state = np.zeros(shape=[dim], dtype=complex)
    
    for i in range(0, d):
        index = i * d + i
        me_input_state[index] = 1
        
    me_input_state = me_input_state / np.sqrt(d)
    me_input_state = np.expand_dims(me_input_state, axis=1)
    rho = projector(me_input_state)
    
    return rho

def compute_plaquette_stabilizer_choi_states(reg_maximally_entangled, reg_comm, num_data_qubits):
    data_qubit_idx_start = 0
    comm_qubit_idx_start = 2*num_data_qubits
    
    reg_meas_channel_in = reg_maximally_entangled.fuse(reg_comm)
    
    for qidx in range(num_data_qubits):
        data_qidx = data_qubit_idx_start + qidx
        comm_qidx = comm_qubit_idx_start + qidx
        
        CZ = ControlledZ(num_qubits=reg_meas_channel_in.num_qubits, 
                         qubit_idxs=[data_qidx, comm_qidx], 
                         is_idling=True)
        
        reg_meas_channel_in = CZ(reg_meas_channel_in)

    ghz_minus_projector = ghz_minus_state(num_comm_qubits=num_data_qubits)
    ghz_plus_projector = ghz_plus_state(num_comm_qubits=num_data_qubits)
    
    measurement_operator = MeasurementOperator(qubit_idxs=list(range(comm_qubit_idx_start, 
                                                                     comm_qubit_idx_start + num_data_qubits)), 
                                               num_qubits=3 * num_data_qubits,
                                               projectors=[ghz_plus_projector, ghz_minus_projector],
                                               outcomes=["+", "-"],
                                               use_pauli_string_projectors=False) 
    

    outcomes = measurement_operator(reg_meas_channel_in)
    
    choi_state_plus = Register(num_qubits=2*num_data_qubits)
    choi_state_minus = Register(num_qubits=2*num_data_qubits)
    
    choi_state_plus.rho = outcomes["+"]["register"].rho * outcomes["+"]["probability"]
    choi_state_minus.rho = outcomes["-"]["register"].rho * outcomes["-"]["probability"]
    
    return choi_state_plus, choi_state_minus

def compute_vertex_stabilizer_choi_states(reg_maximally_entangled, reg_comm, num_data_qubits):    
    data_qubit_idx_start = 0
    comm_qubit_idx_start = 2*num_data_qubits
    
    reg_meas_channel_in = reg_maximally_entangled.fuse(reg_comm)
    
    for qidx in range(num_data_qubits):
        data_qidx = data_qubit_idx_start + qidx
        comm_qidx = comm_qubit_idx_start + qidx
        
        H = Hadamard(num_qubits=reg_meas_channel_in.num_qubits, 
                     qubit_idxs=[data_qidx],
                     is_idling=True,
                     is_memory_qubit=True)
        
        CZ = ControlledZ(num_qubits=reg_meas_channel_in.num_qubits, 
                         qubit_idxs=[data_qidx, comm_qidx],
                         is_idling=True)
        
        reg_meas_channel_in = H(CZ(H(reg_meas_channel_in)))

    ghz_minus_projector = ghz_minus_state(num_comm_qubits=num_data_qubits)
    ghz_plus_projector = ghz_plus_state(num_comm_qubits=num_data_qubits)
    
    measurement_operator = MeasurementOperator(qubit_idxs=list(range(comm_qubit_idx_start, 
                                                                     comm_qubit_idx_start + num_data_qubits)), 
                                               num_qubits=3 * num_data_qubits,
                                               projectors=[ghz_plus_projector, ghz_minus_projector],
                                               outcomes=["+", "-"],
                                               use_pauli_string_projectors=False)
    

    outcomes = measurement_operator(reg_meas_channel_in)
    
    choi_state_plus = Register(num_qubits=2*num_data_qubits)
    choi_state_minus = Register(num_qubits=2*num_data_qubits)
    
    choi_state_plus.rho = outcomes["+"]["register"].rho * outcomes["+"]["probability"]
    choi_state_minus.rho = outcomes["-"]["register"].rho * outcomes["-"]["probability"]
    
    return choi_state_plus, choi_state_minus
    
def compute_plaquette_pauli_channel_choi_states(num_data_qubits, pauli_string = []):
    choi_in = Register(num_qubits=2*num_data_qubits)
    choi_in.rho = form_maximally_entangled_input_state(num_data_qubits=num_data_qubits) 
    
    pauli_op = PauliOperator(qubit_idxs=list(range(0, num_data_qubits)), 
                             num_qubits=2 * num_data_qubits, 
                             pauli_strings=[pauli_string], 
                             weights=[1.])

    term1 = fuse_operators([pauli_I()] * (2 * num_data_qubits))
    term2 = fuse_operators(([pauli_Z()] * (num_data_qubits)) + ([pauli_I()] * (num_data_qubits)))
    P_plus = (term1 + term2) / np.sqrt(2.)
    P_minus = (term1 - term2) / np.sqrt(2.)
    
    rho_plus = P_plus @ choi_in.rho @ adj(P_plus)
    rho_minus = P_minus @ choi_in.rho @ adj(P_minus)
    
    reg_plus = Register(num_qubits=2*num_data_qubits)
    reg_minus = Register(num_qubits=2*num_data_qubits)
    reg_plus.rho = rho_plus
    reg_minus.rho = rho_minus
    reg_plus = pauli_op(reg_plus)
    reg_minus = pauli_op(reg_minus)
    
    return reg_plus, reg_minus
    
def compute_vertex_pauli_channel_choi_states(num_data_qubits, pauli_string = []):
    choi_in = Register(num_qubits=2*num_data_qubits)
    choi_in.rho = form_maximally_entangled_input_state(num_data_qubits=num_data_qubits) 
    
    pauli_op = PauliOperator(qubit_idxs=list(range(0, num_data_qubits)), 
                             num_qubits=2 * num_data_qubits, 
                             pauli_strings=[pauli_string], 
                             weights=[1.])

    term1 = fuse_operators([pauli_I()] * (2 * num_data_qubits))
    term2 = fuse_operators(([pauli_X()] * (num_data_qubits)) + ([pauli_I()] * (num_data_qubits)))
    P_plus = (term1 + term2) / np.sqrt(2.)
    P_minus = (term1 - term2) / np.sqrt(2.)
    
    rho_plus = P_plus @ choi_in.rho @ adj(P_plus)
    rho_minus = P_minus @ choi_in.rho @ adj(P_minus)
    
    reg_plus = Register(num_qubits=2*num_data_qubits)
    reg_minus = Register(num_qubits=2*num_data_qubits)
    reg_plus.rho = rho_plus
    reg_minus.rho = rho_minus
    reg_plus = pauli_op(reg_plus)
    reg_minus = pauli_op(reg_minus)
    
    return reg_plus, reg_minus

def compute_pauli_string_error_probability(post_measurement_choi_state, pauli_channel_choi_state):
    rho_channel = post_measurement_choi_state.rho
    rho_pauli = pauli_channel_choi_state.rho
    
    p = np.trace(rho_channel @ rho_pauli)
    p = np.real(p)
    
    return p

def average_choi_states_across_ghz_attempts(reg_me, data_qubit_idxs, p_ghz_success):
    total_weight = 0.0

    reg_work = deepcopy(reg_me)
    reg_accum = deepcopy(reg_me)
    
    ch_dec = Decoherence(
        qubit_idxs=data_qubit_idxs,
        num_qubits=reg_me.num_qubits,
        t=1,
        tau_phase_damping=LINK_ESTABLISHMENT_DECOHERENCE_TIME_CONSTANT,
        tau_amplitude_damping=LINK_ESTABLISHMENT_DECOHERENCE_TIME_CONSTANT
    )

    reg_accum.rho = reg_accum.rho * 0.
    
    for k in range(MAX_LINK_CREATION_ATTEMPTS):
        w = p_ghz_success * ((1 - p_ghz_success) ** k)
        
        reg_accum.rho += w * reg_work.rho
        total_weight += w
        
        reg_work.rho = ch_dec(reg_work.rho)

    p_fail = (1. - p_ghz_success)**MAX_LINK_CREATION_ATTEMPTS
    
    reg_accum.rho = reg_accum.rho / total_weight
    reg_accum.rho = reg_accum.rho / np.trace(reg_accum.rho)
    
    return reg_accum, reg_work, p_fail

def get_orthogonal_pauli_strings(pauli_strings, measurement_type, num_qubits):
    choi_groups = []
    orthogonal_pauli_strings = []
    
    for pauli_string in pauli_strings:
        if measurement_type == "plaquette":
            plus, minus = compute_plaquette_pauli_channel_choi_states(num_data_qubits=num_qubits, 
                                                                      pauli_string=pauli_string)
        else:
            plus, minus = compute_vertex_pauli_channel_choi_states(num_data_qubits=num_qubits, 
                                                                   pauli_string=pauli_string)
        
        new_group = True
        
        for gidx, g in enumerate(choi_groups):
            if not are_choi_states_orthogonal(g[0], plus):
                choi_groups[gidx].append(plus)
                new_group = False
        
        for gidx, g in enumerate(choi_groups):
            if not are_choi_states_orthogonal(g[0], minus):
                choi_groups[gidx].append(minus)
                new_group = False
                    
        if new_group:
            choi_groups.append([plus, minus])
            orthogonal_pauli_strings.append(pauli_string)
    
    return orthogonal_pauli_strings

def compute_error_vectors(meas_choi_state, channel_fn, pauli_strings, num_qubits):
    """
    channel_fn(num_data_qubits, pauli_string) must return (choi_plus, choi_minus)
    """
    p_err = []
    p_err_flipped = []

    for pauli_string in pauli_strings:
        choi_plus, choi_minus = channel_fn(num_qubits, pauli_string)

        p = compute_pauli_string_error_probability(meas_choi_state, choi_plus)
        p_flipped = compute_pauli_string_error_probability(meas_choi_state, choi_minus)

        p_err.append(p)
        p_err_flipped.append(p_flipped)

    return np.array(p_err), np.array(p_err_flipped)

def df_case(error_list, flipped_list, strings, ghz_success, meas_error):
    strings = ["".join(string) for string in strings]
     
    return pd.DataFrame({
        "Error": strings,
        "GHZ Success": ghz_success,
        "Meas. Error": meas_error,
        "Plaquette(Z)": error_list,
        "Vertex(X)": flipped_list
    })
    
def normalize_columns(df):
    prob_cols = ["Plaquette(Z)", "Vertex(X)"]
    s = df[prob_cols].sum(axis=0)
    df = df.copy()
    df[prob_cols] = df[prob_cols].div(s, axis=1)
    return df


NUM_QUBITS = 4

# Compute GHZ outcomes
ghz_success_probability, communication_register = prepare_reflection_ghz_register(NUM_QUBITS)

reg_me = Register(num_qubits=2*NUM_QUBITS)
reg_me.rho = form_maximally_entangled_input_state(num_data_qubits=NUM_QUBITS)

reg_me_dec, reg_me_fail, p_ghz_fail = average_choi_states_across_ghz_attempts(
    reg_me, list(range(NUM_QUBITS)), p_ghz_success=ghz_success_probability
)

# Compute stabilizer measurement Choi states
plaq_plus, plaq_minus = compute_plaquette_stabilizer_choi_states(reg_me_dec, communication_register, NUM_QUBITS)
vert_plus, vert_minus = compute_vertex_stabilizer_choi_states(reg_me_dec, communication_register, NUM_QUBITS)

# Prepare Pauli strings
pauli_strings = form_pauli_strings(NUM_QUBITS)
plaq_strings = get_orthogonal_pauli_strings(pauli_strings, "plaquette", NUM_QUBITS)
vert_strings = get_orthogonal_pauli_strings(pauli_strings, "vertex", NUM_QUBITS)

# --- Measurement succeeds, GHZ succeeds ---
p_plaq_noerr, p_plaq_flip = compute_error_vectors(plaq_plus, compute_plaquette_pauli_channel_choi_states, plaq_strings, NUM_QUBITS)
p_vert_noerr, p_vert_flip = compute_error_vectors(vert_plus, compute_vertex_pauli_channel_choi_states, vert_strings, NUM_QUBITS)

# --- GHZ fails, measurement still applied to degraded resource ---
p_plaq_fail, p_plaq_fail_flip = compute_error_vectors(reg_me_fail, compute_plaquette_pauli_channel_choi_states, plaq_strings, NUM_QUBITS)
p_vert_fail, p_vert_fail_flip = compute_error_vectors(reg_me_fail, compute_vertex_pauli_channel_choi_states, vert_strings, NUM_QUBITS)

p_ghz_success = 1. - p_ghz_fail

df_no_meas_no_ghz = df_case(p_ghz_success * p_plaq_noerr,  p_ghz_success * p_vert_noerr,  plaq_strings, True,  False)
df_meas_no_ghz    = df_case(p_ghz_success * p_plaq_flip,   p_ghz_success * p_vert_flip,   plaq_strings, True,  True)
df_no_meas_ghz    = df_case(p_ghz_fail * p_plaq_fail, p_ghz_fail * p_vert_fail, plaq_strings, False, False)
df_meas_ghz       = df_case(p_ghz_fail * p_plaq_fail_flip, p_ghz_fail * p_vert_fail_flip, plaq_strings, False, True)

df_merged = pd.concat([df_no_meas_no_ghz, df_meas_no_ghz, df_no_meas_ghz, df_meas_ghz], axis=0)
df_merged = normalize_columns(df_merged)
df_merged.sort_values(by=["Error"], inplace=True)

df_merged.to_csv("deneme.csv", index=False)