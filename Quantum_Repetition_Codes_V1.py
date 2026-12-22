# Quantum_Repetition_Codes V1 



# =====================================================================
# Quantum_Repetition_Codes_V1.py
# =====================================================================
#
# IBM QUANTUM REPETITION CODES
#
# Three Temporal Predictors
# Five-Qubit Syndrome Circuit
# Adaptive Quantum Recovery
# Conditional Likelihood Training
# Exact Cardinality Normalization
# Exact Global MAP
#
# LOTO 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro
# 16 GB RAM
#
# Lokalna simulacija kvantnog kola.
# Bez izvrsavanja na fizickom kvantnom racunaru.
#
# =====================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import random
import math
import hashlib
import itertools
import re

from pathlib import Path
from dataclasses import dataclass

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import Operator


# =====================================================================
# REPRODUKTIVNOST
# =====================================================================

random.seed(39)
np.random.seed(39)


# =====================================================================
# CSV FAJLOVI
# =====================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# =====================================================================
# KONFIGURACIJA
# =====================================================================

N_NUMBERS = 39
DRAW_SIZE = 7

MAX_CONSECUTIVE = 4

N_QUBITS = 5

N_PREDICTORS = 3
N_SYNDROMES = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_ROWS = 150

RECENT_WINDOW = 8

TRAINING_STEPS = (
    0,
    4,
    12,
    24,
    40
)

LEARNING_RATE = 0.025

BETA1 = 0.90
BETA2 = 0.999

OPTIMIZER_EPS = 1.0e-8

PROBABILITY_EPS = 1.0e-10

ANGLE_LIMIT = 0.70

DETAILS = False
RUN_INTERNAL_CHECKS = True

LINE = "=" * 66


# =====================================================================
# SINDROMSKE KOREKCIJE
# =====================================================================
#
# s0 = q0 XOR q1
# s1 = q1 XOR q2
#
# syndrome = s0 + 2*s1
#
# 0 = 00 = sva tri odgovora su ista
# 1 = 01 = prvi odgovor se razlikuje
# 2 = 10 = treci odgovor se razlikuje
# 3 = 11 = drugi odgovor se razlikuje
#
# Logicki izlaz je q0.
#
# Standardna vecinska korekcija zahteva promenu q0
# samo u sindromu 1.
#
# =====================================================================

MAJORITY_ANGLES = np.array(

    [
        0.0,
        math.pi,
        0.0,
        0.0
    ],

    dtype=np.float64

)

UNCORRECTED_ANGLES = np.zeros(

    N_SYNDROMES,

    dtype=np.float64

)


# =====================================================================
# POMOCNE FUNKCIJE
# =====================================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def format_combination(combination):

    return " ".join(

        f"{int(number):02d}"

        for number in combination

    )


def maximum_run(combination):

    values = sorted(

        int(number)

        for number in combination

    )

    if not values:

        return 0

    longest = 1
    current = 1

    for previous, value in zip(

        values[:-1],

        values[1:]

    ):

        if value == previous + 1:

            current += 1

        else:

            current = 1

        longest = max(

            longest,

            current

        )

    return longest


def validate_combination(combination):

    require(
        len(combination) == DRAW_SIZE,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(combination)) == DRAW_SIZE,
        "NEXT ima duplikate."
    )

    require(
        all(
            1 <= x <= N_NUMBERS
            for x in combination
        ),
        "NEXT ima broj izvan intervala 1-39."
    )

    require(
        maximum_run(combination) <= MAX_CONSECUTIVE,
        "NEXT ima vise od cetiri uzastopna broja."
    )


def make_signature(*arrays):

    digest = hashlib.sha256()

    for array in arrays:

        value = np.ascontiguousarray(array)

        digest.update(

            str(value.shape).encode("ascii")

        )

        digest.update(

            value.tobytes()

        )

    return digest.hexdigest()


def safe_probability(values):

    return np.clip(

        values,

        PROBABILITY_EPS,

        1.0 - PROBABILITY_EPS

    )


# =====================================================================
# UCITAVANJE CSV PODATAKA
# =====================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl nije pronadjen: {path}"
        )

    rows = []

    with path.open(

        "r",

        encoding="utf-8-sig",

        newline=""

    ) as handle:

        for line_number, raw in enumerate(

            handle,

            1

        ):

            line = raw.strip()

            if not line:

                continue

            line = line.replace('"', "")

            parts = [

                value

                for value in re.split(

                    r"[,;\s|]+",

                    line

                )

                if value

            ]

            if len(parts) != DRAW_SIZE:

                raise ValueError(

                    f"{path.name}, red {line_number}: "

                    f"ocekujem 7 brojeva, dobijeno {len(parts)}."

                )

            try:

                values = tuple(

                    int(value)

                    for value in parts

                )

            except ValueError as error:

                raise ValueError(

                    f"{path.name}, red {line_number}: "

                    "neispravan ceo broj."

                ) from error

            if len(set(values)) != DRAW_SIZE:

                raise ValueError(

                    f"{path.name}, red {line_number}: "

                    "duplirani brojevi."

                )

            if min(values) < 1 or max(values) > N_NUMBERS:

                raise ValueError(

                    f"{path.name}, red {line_number}: "

                    "broj izvan intervala 1-39."

                )

            rows.append(

                tuple(sorted(values))

            )

    require(

        len(rows) >= MIN_ROWS,

        f"{path.name}: nedovoljno istorijskih kola."

    )

    return np.asarray(

        rows,

        dtype=np.int16

    )


def encode_draws(draws):

    encoded = np.zeros(

        (len(draws), N_NUMBERS),

        dtype=np.uint8

    )

    encoded[

        np.arange(len(draws))[:, None],

        draws - 1

    ] = 1

    require(

        np.all(
            encoded.sum(axis=1) == DRAW_SIZE
        ),

        "Neispravno binarno kodiranje."

    )

    return encoded


# =====================================================================
# TRI VREMENSKA PREDIKTORA
# =====================================================================
#
# Prediktor A:
#
#     Uslovni prelaz iz prethodnog kola.
#
# Prediktor B:
#
#     Uslovna raspodela povratka broja.
#
# Prediktor C:
#
#     Uslovna raspodela nakon razlicite zastupljenosti
#     u prethodnih osam kola.
#
# Svaki prediktor koristi celu do tada raspolozivu istoriju.
#
# Redosled:
#
#     1. Formiranje predikcije
#     2. Posmatranje stvarnog rezultata
#     3. Azuriranje naucenih statistika
#
# =====================================================================

class TemporalEstimator:

    def __init__(

        self,

        state_count,

        local_strength,

        pooled_strength

    ):

        self.state_count = state_count

        self.local_strength = float(
            local_strength
        )

        self.pooled_strength = float(
            pooled_strength
        )

        self.local_total = np.zeros(

            (N_NUMBERS, state_count),

            dtype=np.float64

        )

        self.local_success = np.zeros_like(

            self.local_total

        )

        self.pooled_total = np.zeros(

            state_count,

            dtype=np.float64

        )

        self.pooled_success = np.zeros_like(

            self.pooled_total

        )

        self.indices = np.arange(

            N_NUMBERS,

            dtype=np.int64

        )

    def predict(

        self,

        states,

        global_rate

    ):

        states = np.asarray(

            states,

            dtype=np.int64

        )

        require(

            states.shape == (N_NUMBERS,),

            "Neispravan broj vremenskih stanja."

        )

        require(

            int(states.min()) >= 0 and

            int(states.max()) < self.state_count,

            "Vremensko stanje izvan granica."

        )

        pooled = (

            self.pooled_success[states] +

            self.pooled_strength *
            global_rate

        ) / (

            self.pooled_total[states] +

            self.pooled_strength

        )

        total = self.local_total[

            self.indices,

            states

        ]

        success = self.local_success[

            self.indices,

            states

        ]

        predicted = (

            success +

            self.local_strength *
            pooled

        ) / (

            total +

            self.local_strength

        )

        return safe_probability(

            predicted

        )

    def update(

        self,

        states,

        target

    ):

        states = np.asarray(

            states,

            dtype=np.int64

        )

        target = np.asarray(

            target,

            dtype=np.float64

        )

        self.local_total[

            self.indices,

            states

        ] += 1.0

        self.local_success[

            self.indices,

            states

        ] += target

        self.pooled_total += np.bincount(

            states,

            minlength=self.state_count

        )

        self.pooled_success += np.bincount(

            states,

            weights=target,

            minlength=self.state_count

        )


# =====================================================================
# STANJA POVRATKA BROJA
# =====================================================================

RETURN_BOUNDARIES = np.array(

    [
        1,
        2,
        3,
        5,
        8,
        13,
        21,
        34
    ],

    dtype=np.int64

)


def return_states(

    last_seen,

    current_time

):

    elapsed = (

        current_time -

        last_seen

    )

    states = np.searchsorted(

        RETURN_BOUNDARIES,

        elapsed,

        side="left"

    ).astype(np.int64)

    unseen = last_seen < 0

    states[unseen] = (

        len(RETURN_BOUNDARIES) + 1

    )

    return states


# =====================================================================
# HRONOLOSKA KONSTRUKCIJA PREDIKTORA
# =====================================================================

def build_temporal_predictions(encoded):

    n, width = encoded.shape

    require(

        width == N_NUMBERS,

        "Pogresna sirina istorijskih podataka."

    )

    predictor_a = TemporalEstimator(

        state_count=2,

        local_strength=96.0,

        pooled_strength=128.0

    )

    predictor_b = TemporalEstimator(

        state_count=len(RETURN_BOUNDARIES) + 2,

        local_strength=72.0,

        pooled_strength=192.0

    )

    predictor_c = TemporalEstimator(

        state_count=RECENT_WINDOW + 1,

        local_strength=80.0,

        pooled_strength=160.0

    )

    predictions = np.empty(

        (n, N_NUMBERS, N_PREDICTORS),

        dtype=np.float64

    )

    last_seen = np.full(

        N_NUMBERS,

        -1,

        dtype=np.int64

    )

    rolling_count = np.zeros(

        N_NUMBERS,

        dtype=np.int64

    )

    observed_successes = 0.0
    observed_entries = 0

    for current in range(n):

        current_draw = encoded[
            current
        ].astype(np.int64)

        observed_successes += float(

            current_draw.sum()

        )

        observed_entries += N_NUMBERS

        global_rate = (

            observed_successes /

            observed_entries

        )

        rolling_count += current_draw

        if current >= RECENT_WINDOW:

            rolling_count -= encoded[

                current - RECENT_WINDOW

            ].astype(np.int64)

        last_seen[

            current_draw == 1

        ] = current

        state_a = current_draw

        state_b = return_states(

            last_seen,

            current + 1

        )

        state_c = rolling_count.copy()

        predictions[current, :, 0] = (

            predictor_a.predict(

                state_a,

                global_rate

            )

        )

        predictions[current, :, 1] = (

            predictor_b.predict(

                state_b,

                global_rate

            )

        )

        predictions[current, :, 2] = (

            predictor_c.predict(

                state_c,

                global_rate

            )

        )

        # Tek nakon predikcije koristimo stvarno naredno kolo.

        if current + 1 < n:

            target = encoded[
                current + 1
            ]

            predictor_a.update(

                state_a,

                target

            )

            predictor_b.update(

                state_b,

                target

            )

            predictor_c.update(

                state_c,

                target

            )

    require(

        np.all(np.isfinite(predictions)),

        "Vremenski prediktori daju nekonacne vrednosti."

    )

    require(

        np.all(predictions > 0.0) and

        np.all(predictions < 1.0),

        "Neispravne vremenske verovatnoce."

    )

    return predictions


# =====================================================================
# QUANTUM REPETITION CODE
# =====================================================================
#
# q0 = procena vremenskog prediktora A
# q1 = procena vremenskog prediktora B
# q2 = procena vremenskog prediktora C
#
# q3 = q0 XOR q1
# q4 = q1 XOR q2
#
# Nakon izracunavanja sindroma slede reverzibilne
# operacije koje izdvajaju logicki odgovor.
#
# q1 i q2 se vracaju u |0>.
#
# Preostali registri:
#
#     q0 = logicki odgovor
#     q3 = prvi sindrom
#     q4 = drugi sindrom
#
# Svaki sindrom dobija zasebnu RY korekciju.
#
# =====================================================================

class QuantumRepetitionCode:

    def __init__(self):

        self.n_qubits = N_QUBITS

        self.syndrome_circuit = (
            self.build_syndrome_circuit()
        )

        self.syndrome_operator = np.asarray(

            Operator(
                self.syndrome_circuit
            ).data,

            dtype=np.complex128

        )

        self.logical_indices = np.empty(

            (N_SYNDROMES, 2),

            dtype=np.int64

        )

        for syndrome in range(N_SYNDROMES):

            s0 = syndrome & 1

            s1 = (
                syndrome >> 1
            ) & 1

            base = (

                (s0 << 3) |

                (s1 << 4)

            )

            self.logical_indices[
                syndrome,
                0
            ] = base

            self.logical_indices[
                syndrome,
                1
            ] = base | 1

        # Pocetna stanja imaju q3=q4=0.
        # Zato koristimo prvih osam ulaznih kolona.

        self.active_operator = (

            self.syndrome_operator[

                self.logical_indices.reshape(-1),

                :8

            ]

        )

        require(

            np.max(
                np.abs(
                    self.active_operator.imag
                )
            ) < 1.0e-12,

            "Neocekivana kompleksna faza sindromskog kola."

        )

        self.active_operator = (

            self.active_operator.real.copy()

        )

        identity = (

            self.active_operator.T @

            self.active_operator

        )

        require(

            np.allclose(

                identity,

                np.eye(8),

                atol=1.0e-12,

                rtol=0.0

            ),

            "Sindromsko preslikavanje nije unitarno."

        )

    def build_syndrome_circuit(self):

        circuit = QuantumCircuit(
            N_QUBITS
        )

        # Stabilizator Z0 Z1

        circuit.cx(0, 3)

        circuit.cx(1, 3)

        # Stabilizator Z1 Z2

        circuit.cx(1, 4)

        circuit.cx(2, 4)

        # Reverzibilno izdvajanje logickog kubita.
        #
        # q1 = q0 XOR s0
        #
        # q2 = q0 XOR s0 XOR s1

        circuit.cx(0, 1)

        circuit.cx(3, 1)

        circuit.cx(0, 2)

        circuit.cx(3, 2)

        circuit.cx(4, 2)

        return circuit

    def append_recovery(

        self,

        circuit,

        angles

    ):

        angles = np.asarray(

            angles,

            dtype=np.float64

        )

        require(

            angles.shape == (N_SYNDROMES,),

            "Potrebna su cetiri ugla korekcije."

        )

        for syndrome in range(N_SYNDROMES):

            angle = float(
                angles[syndrome]
            )

            if abs(angle) < 1.0e-15:

                continue

            s0 = syndrome & 1

            s1 = (
                syndrome >> 1
            ) & 1

            if s0 == 0:

                circuit.x(3)

            if s1 == 0:

                circuit.x(4)

            # Dvostruko kontrolisana RY rotacija.
            #
            # Egzaktno razlaganje preko CRY i CX.

            circuit.cry(
                angle / 2.0,
                4,
                0
            )

            circuit.cx(
                3,
                4
            )

            circuit.cry(
                -angle / 2.0,
                4,
                0
            )

            circuit.cx(
                3,
                4
            )

            circuit.cry(
                angle / 2.0,
                3,
                0
            )

            if s1 == 0:

                circuit.x(4)

            if s0 == 0:

                circuit.x(3)

        return circuit

    def build_recovery_operator(

        self,

        angles

    ):

        circuit = QuantumCircuit(
            N_QUBITS
        )

        self.append_recovery(

            circuit,

            angles

        )

        operator = np.asarray(

            Operator(circuit).data,

            dtype=np.complex128

        )

        indices = self.logical_indices.reshape(-1)

        active = operator[

            np.ix_(
                indices,
                indices
            )

        ]

        require(

            np.max(
                np.abs(active.imag)
            ) < 1.0e-11,

            "Neocekivana faza korekcionog operatora."

        )

        active = active.real.copy()

        require(

            np.allclose(

                active.T @ active,

                np.eye(8),

                atol=1.0e-10,

                rtol=0.0

            ),

            "Korekcioni operator nije unitaran."

        )

        return active

    def direct_statevector(

        self,

        probabilities,

        angles

    ):

        probabilities = np.asarray(

            probabilities,

            dtype=np.float64

        )

        require(

            probabilities.shape == (3,),

            "Potrebne su tri ulazne verovatnoce."

        )

        circuit = QuantumCircuit(
            N_QUBITS
        )

        for qubit, probability in enumerate(
            probabilities
        ):

            angle = (

                2.0 *

                math.asin(

                    math.sqrt(

                        float(probability)

                    )

                )

            )

            circuit.ry(

                angle,

                qubit

            )

        circuit.compose(

            self.syndrome_circuit,

            inplace=True

        )

        self.append_recovery(

            circuit,

            angles

        )

        state = Statevector.from_instruction(
            circuit
        )

        amplitudes = np.asarray(

            state.data,

            dtype=np.complex128

        )

        probability_one = float(

            np.sum(

                np.abs(

                    amplitudes[1::2]

                ) ** 2

            )

        )

        return probability_one, amplitudes

    def prepare_amplitudes(

        self,

        predictions

    ):

        predictions = np.asarray(

            predictions,

            dtype=np.float64

        )

        require(

            predictions.shape[-1] == 3,

            "Kvantno kodiranje zahteva tri procene."

        )

        require(

            np.all(predictions >= 0.0) and

            np.all(predictions <= 1.0),

            "Ulazne verovatnoce izvan granica."

        )

        original_shape = predictions.shape[:-1]

        flat = predictions.reshape(
            -1,
            3
        )

        zero = np.sqrt(

            1.0 - flat

        )

        one = np.sqrt(
            flat
        )

        # Egzaktne amplitude proizvoda tri RY stanja.
        #
        # Qiskit little-endian:
        #
        # indeks = q0 + 2*q1 + 4*q2

        initial = np.empty(

            (len(flat), 8),

            dtype=np.float64

        )

        for basis in range(8):

            value = np.ones(

                len(flat),

                dtype=np.float64

            )

            for qubit in range(3):

                if basis & (1 << qubit):

                    value *= one[
                        :,
                        qubit
                    ]

                else:

                    value *= zero[
                        :,
                        qubit
                    ]

            initial[:, basis] = value

        # Qiskit sindromski operator direktno transformise
        # amplitude svakog istorijskog uzorka.

        transformed = (

            initial @

            self.active_operator.T

        )

        norm = np.einsum(

            "ij,ij->i",

            transformed,

            transformed

        )

        require(

            np.allclose(

                norm,

                1.0,

                atol=1.0e-10,

                rtol=0.0

            ),

            "Kvantne amplitude nisu normalizovane."

        )

        return transformed.reshape(

            original_shape +

            (N_SYNDROMES, 2)

        )

    def recover(

        self,

        amplitudes,

        angles

    ):

        operator = self.build_recovery_operator(
            angles
        )

        shape = amplitudes.shape[:-2]

        flat = amplitudes.reshape(
            -1,
            8
        )

        corrected = (

            flat @

            operator.T

        )

        norm = np.einsum(

            "ij,ij->i",

            corrected,

            corrected

        )

        require(

            np.allclose(

                norm,

                1.0,

                atol=1.0e-10,

                rtol=0.0

            ),

            "Korigovano kvantno stanje nije normalizovano."

        )

        probabilities = np.sum(

            corrected[:, 1::2] ** 2,

            axis=1

        )

        return safe_probability(

            probabilities.reshape(shape)

        )


# =====================================================================
# ANALITICKO IZVODJENJE KVANTNE KOREKCIJE
# =====================================================================
#
# Za svaki sindrom imamo amplitude a_s i b_s.
#
# Posle RY(theta_s):
#
#     b'_s =
#         a_s sin(theta_s/2)
#         +
#         b_s cos(theta_s/2)
#
# P(1) = suma_s |b'_s|^2
#
# Izvod:
#
# dP/dtheta_s =
#
#     b'_s *
#     (
#         a_s cos(theta_s/2)
#         -
#         b_s sin(theta_s/2)
#     )
#
# Izvod se koristi za ucenje uglova.
#
# Finalne predikcije racuna Qiskit operator.
#
# =====================================================================

def quantum_probability_and_gradient(

    amplitudes,

    angles

):

    a = amplitudes[..., 0]

    b = amplitudes[..., 1]

    cosine = np.cos(

        angles / 2.0

    )

    sine = np.sin(

        angles / 2.0

    )

    corrected_one = (

        a * sine +

        b * cosine

    )

    corrected_zero = (

        a * cosine -

        b * sine

    )

    probabilities = np.sum(

        corrected_one ** 2,

        axis=-1

    )

    gradient = (

        corrected_one *

        corrected_zero

    )

    interior = (

        (probabilities > PROBABILITY_EPS) &

        (probabilities < 1.0 - PROBABILITY_EPS)

    )

    gradient *= interior[..., None]

    return (

        safe_probability(probabilities),

        gradient

    )


# =====================================================================
# EXACT CONDITIONAL DISTRIBUTION
# =====================================================================
#
# Qiskit daje pojedinacne Bornove verovatnoce p_i.
#
# Prelazak na odnose:
#
#     w_i = p_i / (1 - p_i)
#
# Verovatnoca sedmorke S:
#
#     P(S | |S|=7) =
#
#         proizvod w_i / e_7(w)
#
# e_7 je sedmi elementarni simetricni polinom.
#
# Normalizacija se racuna egzaktno.
#
# =====================================================================

def probability_to_odds(probabilities):

    p = safe_probability(
        probabilities
    )

    return (

        p /

        (1.0 - p)

    )


def elementary_symmetric(

    odds,

    cardinality

):

    odds = np.asarray(

        odds,

        dtype=np.float64

    )

    if odds.ndim == 1:

        odds = odds[None, :]

    batch, width = odds.shape

    require(

        0 <= cardinality <= width,

        "Neispravan kardinalitet."

    )

    coefficients = np.zeros(

        (batch, cardinality + 1),

        dtype=np.float64

    )

    coefficients[:, 0] = 1.0

    for position in range(width):

        upper = min(

            position + 1,

            cardinality

        )

        if upper == 0:

            continue

        coefficients[:, 1:upper + 1] += (

            odds[:, position, None] *

            coefficients[:, :upper]

        )

    result = coefficients[
        :,
        cardinality
    ]

    require(

        np.all(np.isfinite(result)),

        "Nekonacan simetricni polinom."

    )

    return result


# =====================================================================
# EGZAKTNE USLOVNE MARGINE
# =====================================================================
#
# Za gradijent cele sedmorke potrebno je:
#
#     P(i pripada kombinaciji | tacno 7)
#
# Racunamo prefiksne i sufiksne polinome.
#
# Izbegavamo numericki nestabilno oduzimanje
# velikih koeficijenata.
#
# =====================================================================

def partition_and_marginals(

    odds,

    cardinality

):

    odds = np.asarray(

        odds,

        dtype=np.float64

    )

    batch, width = odds.shape

    require(

        1 <= cardinality <= width,

        "Neispravan kardinalitet za margine."

    )

    prefix = np.zeros(

        (
            width + 1,

            batch,

            cardinality + 1

        ),

        dtype=np.float64

    )

    prefix[0, :, 0] = 1.0

    for position in range(width):

        prefix[position + 1] = prefix[
            position
        ]

        prefix[
            position + 1,
            :,
            1:
        ] += (

            odds[:, position, None] *

            prefix[
                position,
                :,
                :-1
            ]

        )

    partition = prefix[

        width,

        :,

        cardinality

    ].copy()

    require(

        np.all(np.isfinite(partition)) and

        np.all(partition > 0.0),

        "Neispravan normalizacioni faktor."

    )

    suffix = np.zeros(

        (batch, cardinality + 1),

        dtype=np.float64

    )

    suffix[:, 0] = 1.0

    marginals = np.empty_like(
        odds
    )

    for position in range(

        width - 1,

        -1,

        -1

    ):

        left = prefix[

            position,

            :,

            :cardinality

        ]

        right = suffix[

            :,

            :cardinality

        ][:, ::-1]

        exclude = np.einsum(

            "ij,ij->i",

            left,

            right

        )

        marginals[:, position] = (

            odds[:, position] *

            exclude /

            partition

        )

        suffix[:, 1:] += (

            odds[:, position, None] *

            suffix[:, :-1]

        )

    require(

        np.allclose(

            marginals.sum(axis=1),

            cardinality,

            atol=1.0e-7,

            rtol=0.0

        ),

        "Zbir uslovnih margina nije jednak kardinalitetu."

    )

    require(

        np.all(marginals >= -1.0e-9) and

        np.all(marginals <= 1.0 + 1.0e-9),

        "Uslovne margine izvan granica."

    )

    return partition, marginals


# =====================================================================
# NEGATIVE LOG LIKELIHOOD
# =====================================================================

def conditional_nll(

    probabilities,

    targets,

    cardinality=DRAW_SIZE

):

    probabilities = np.asarray(

        probabilities,

        dtype=np.float64

    )

    targets = np.asarray(

        targets,

        dtype=np.float64

    )

    require(

        probabilities.shape == targets.shape,

        "Neslaganje predikcije i ciljeva."

    )

    require(

        np.all(
            targets.sum(axis=1) == cardinality
        ),

        "Ciljni red ima pogresan broj clanova."

    )

    odds = probability_to_odds(
        probabilities
    )

    partition = elementary_symmetric(

        odds,

        cardinality

    )

    require(

        np.all(partition > 0.0),

        "Nulta masa kombinacija."

    )

    log_numerator = np.sum(

        targets * np.log(odds),

        axis=1

    )

    log_probability = (

        log_numerator -

        np.log(partition)

    )

    require(

        np.all(log_probability <= 1.0e-8),

        "Uslovna verovatnoca veca je od jedan."

    )

    result = -float(

        np.mean(log_probability)

    )

    require(

        math.isfinite(result),

        "NLL nije konacan."

    )

    return result


# =====================================================================
# GRADIJENT ZAJEDNICKE RASPODELE
# =====================================================================
#
# Za logit l_i:
#
#     dNLL / dl_i = marginal_i - target_i
#
# Za svaki ugao kvantne korekcije:
#
#     dNLL / dtheta_s =
#
#     suma_i
#
#       (marginal_i - target_i)
#       *
#       dP_i/dtheta_s
#       /
#       (P_i (1-P_i))
#
# Optimizacija direktno koristi verodostojnost
# cele sedmorke.
#
# =====================================================================

def quantum_loss_and_gradient(

    amplitudes,

    targets,

    angles,

    cardinality=DRAW_SIZE

):

    probabilities, derivative = (
        quantum_probability_and_gradient(

            amplitudes,

            angles

        )
    )

    odds = probability_to_odds(
        probabilities
    )

    partition, marginals = (
        partition_and_marginals(

            odds,

            cardinality

        )
    )

    log_numerator = np.sum(

        targets * np.log(odds),

        axis=1

    )

    loss = float(

        np.mean(

            np.log(partition) -

            log_numerator

        )

    )

    residual = (

        marginals -

        targets

    )

    scale = (

        residual /

        (

            probabilities *

            (1.0 - probabilities)

        )

    )

    gradient = np.einsum(

        "ij,ijs->s",

        scale,

        derivative

    ) / len(targets)

    require(

        math.isfinite(loss) and

        np.all(np.isfinite(gradient)),

        "Neispravan gradijent kvantne korekcije."

    )

    return loss, gradient


# =====================================================================
# UCENJE KVANTNE KOREKCIJE
# =====================================================================
#
# Cetiri nezavisna ugla pocinju od standardne
# vecinske korekcije.
#
# Adam optimizator koristi egzaktni analiticki
# gradijent uslovne verodostojnosti.
#
# Bez slucajnog inicijalizovanja.
# Bez mesanja uzoraka.
#
# =====================================================================

@dataclass
class TrainingState:

    step: int

    angles: np.ndarray

    loss: float


def train_recovery(

    amplitudes,

    targets,

    requested_steps

):

    requested_steps = tuple(

        sorted(

            set(

                int(step)

                for step in requested_steps

            )

        )

    )

    require(

        len(requested_steps) > 0,

        "Nisu zadati koraci ucenja."

    )

    require(

        min(requested_steps) >= 0,

        "Negativan broj koraka ucenja."

    )

    maximum_step = max(
        requested_steps
    )

    offsets = np.zeros(

        N_SYNDROMES,

        dtype=np.float64

    )

    first_moment = np.zeros_like(
        offsets
    )

    second_moment = np.zeros_like(
        offsets
    )

    checkpoints = {}

    for step in range(
        maximum_step + 1
    ):

        angles = (

            MAJORITY_ANGLES +

            offsets

        )

        loss, gradient = (
            quantum_loss_and_gradient(

                amplitudes,

                targets,

                angles

            )
        )

        if step in requested_steps:

            checkpoints[step] = TrainingState(

                step=step,

                angles=angles.copy(),

                loss=loss

            )

        if step == maximum_step:

            break

        iteration = step + 1

        first_moment = (

            BETA1 * first_moment +

            (1.0 - BETA1) * gradient

        )

        second_moment = (

            BETA2 * second_moment +

            (1.0 - BETA2) * gradient ** 2

        )

        corrected_first = (

            first_moment /

            (1.0 - BETA1 ** iteration)

        )

        corrected_second = (

            second_moment /

            (1.0 - BETA2 ** iteration)

        )

        update = (

            LEARNING_RATE *

            corrected_first /

            (

                np.sqrt(corrected_second) +

                OPTIMIZER_EPS

            )

        )

        offsets -= update

        offsets = np.clip(

            offsets,

            -ANGLE_LIMIT,

            ANGLE_LIMIT

        )

    return checkpoints


# =====================================================================
# HRONOLOSKA VALIDACIJA
# =====================================================================

def select_training_step(

    quantum,

    train_amplitudes,

    train_targets,

    validation_amplitudes,

    validation_targets

):

    checkpoints = train_recovery(

        train_amplitudes,

        train_targets,

        TRAINING_STEPS

    )

    best_step = None

    best_nll = math.inf

    scores = []

    for step in TRAINING_STEPS:

        state = checkpoints[
            step
        ]

        probabilities = quantum.recover(

            validation_amplitudes,

            state.angles

        )

        nll = conditional_nll(

            probabilities,

            validation_targets

        )

        scores.append(

            (
                step,

                state.loss,

                nll

            )

        )

        if nll < best_nll:

            best_nll = nll

            best_step = step

    require(

        best_step is not None,

        "Validacija nije izabrala broj koraka."

    )

    return (

        best_step,

        best_nll,

        scores

    )


# =====================================================================
# EXACT GLOBAL MAP
# =====================================================================
#
# Kombinacija se predstavlja preko odvojenih uzastopnih
# segmenata izabranih brojeva.
#
# Svaki segment ima duzinu od 1 do 4.
#
# Izmedju dva segmenta postoji najmanje jedan
# neizabrani broj.
#
# D[i,k] predstavlja najbolju masu izbora k brojeva
# medju prvih i brojeva.
#
# Poslednji broj je:
#
#     neizabran
#
# ili
#
#     kraj jednog od cetiri moguca segmenta.
#
# Svaka dozvoljena kombinacija ima jedinstveno
# razlaganje na maksimalne segmente.
#
# =====================================================================

@dataclass
class MAPSolution:

    combination: tuple

    score: float


def exact_segment_map(

    log_odds,

    cardinality,

    maximum_allowed

):

    log_odds = np.asarray(

        log_odds,

        dtype=np.float64

    )

    width = len(log_odds)

    require(

        np.all(np.isfinite(log_odds)),

        "MAP sadrzi nekonacne ulazne vrednosti."

    )

    prefix = np.zeros(

        width + 1,

        dtype=np.float64

    )

    prefix[1:] = np.cumsum(
        log_odds
    )

    dp = [

        [
            None

            for _ in range(
                cardinality + 1
            )
        ]

        for _ in range(
            width + 1
        )

    ]

    dp[0][0] = (

        0.0,

        tuple()

    )

    for end in range(
        1,
        width + 1
    ):

        dp[end][0] = (

            0.0,

            tuple()

        )

        for count in range(

            1,

            min(end, cardinality) + 1

        ):

            best = dp[
                end - 1
            ][count]

            for run in range(

                1,

                min(
                    maximum_allowed,
                    count,
                    end
                ) + 1

            ):

                start = (

                    end - run + 1

                )

                previous_end = max(

                    0,

                    start - 2

                )

                previous_count = (

                    count - run

                )

                previous = dp[

                    previous_end

                ][previous_count]

                if previous is None:

                    continue

                segment_score = (

                    prefix[end] -

                    prefix[start - 1]

                )

                score = (

                    previous[0] +

                    float(segment_score)

                )

                combination = (

                    previous[1] +

                    tuple(

                        range(
                            start,
                            end + 1
                        )

                    )

                )

                if (

                    best is None

                    or

                    score > best[0]

                    or

                    (

                        score == best[0]

                        and

                        combination < best[1]

                    )

                ):

                    best = (

                        score,

                        combination

                    )

            dp[end][count] = best

    result = dp[
        width
    ][cardinality]

    require(

        result is not None,

        "Ne postoji dozvoljeni MAP maksimum."

    )

    return MAPSolution(

        combination=result[1],

        score=float(result[0])

    )


# =====================================================================
# NEXT
# =====================================================================

@dataclass
class NextPrediction:

    combination: tuple

    probabilities: np.ndarray

    conditional_marginals: np.ndarray

    syndrome_masses: np.ndarray

    log_probability: float

    probability: float

    partition: float


def predict_next(

    quantum,

    amplitudes,

    angles

):

    probabilities = quantum.recover(

        amplitudes,

        angles

    )

    require(

        probabilities.shape == (N_NUMBERS,),

        "NEXT nema 39 kvantnih verovatnoca."

    )

    odds = probability_to_odds(
        probabilities
    )

    partition, marginals = (
        partition_and_marginals(

            odds[None, :],

            DRAW_SIZE

        )
    )

    log_odds = np.log(
        odds
    )

    solution = exact_segment_map(

        log_odds,

        DRAW_SIZE,

        MAX_CONSECUTIVE

    )

    validate_combination(
        solution.combination
    )

    indices = np.asarray(

        solution.combination,

        dtype=np.int64

    ) - 1

    direct_score = float(

        log_odds[indices].sum()

    )

    require(

        abs(
            direct_score -
            solution.score
        ) < 1.0e-9,

        "MAP i direktna verovatnoca se ne slazu."

    )

    log_probability = (

        direct_score -

        math.log(
            float(partition[0])
        )

    )

    require(

        log_probability <= 1.0e-9,

        "NEXT ima neispravnu uslovnu verovatnocu."

    )

    syndrome_masses = np.sum(

        amplitudes ** 2,

        axis=-1

    )

    require(

        np.allclose(

            syndrome_masses.sum(axis=1),

            1.0,

            atol=1.0e-10,

            rtol=0.0

        ),

        "Sindrome nije moguce normalizovati."

    )

    return NextPrediction(

        combination=solution.combination,

        probabilities=probabilities.copy(),

        conditional_marginals=marginals[
            0
        ].copy(),

        syndrome_masses=syndrome_masses,

        log_probability=log_probability,

        probability=math.exp(
            log_probability
        ),

        partition=float(
            partition[0]
        )

    )


# =====================================================================
# PROVERA SINDROMSKOG KOLA
# =====================================================================

def check_syndrome_circuit(quantum):

    for basis in range(8):

        bits = np.array(

            [

                (basis >> 0) & 1,

                (basis >> 1) & 1,

                (basis >> 2) & 1

            ],

            dtype=np.float64

        )

        a = int(bits[0])
        b = int(bits[1])
        c = int(bits[2])

        s0 = a ^ b

        s1 = b ^ c

        expected_syndrome = (

            s0 + 2 * s1

        )

        amplitudes = quantum.prepare_amplitudes(
            bits
        )

        masses = np.sum(

            amplitudes ** 2,

            axis=1

        )

        require(

            abs(

                float(
                    masses[expected_syndrome]
                ) - 1.0

            ) < 1.0e-10,

            "Pogresan sindrom baznog stanja."

        )

        majority = int(

            a + b + c >= 2

        )

        probability, _ = quantum.direct_statevector(

            bits,

            MAJORITY_ANGLES

        )

        require(

            abs(
                probability -
                majority
            ) < 1.0e-10,

            "Vecinska kvantna korekcija nije ispravna."

        )

        uncorrected, _ = quantum.direct_statevector(

            bits,

            UNCORRECTED_ANGLES

        )

        require(

            abs(
                uncorrected -
                a
            ) < 1.0e-10,

            "Nekorigovani kvantni izlaz nije ispravan."

        )


# =====================================================================
# PROVERA DIREKTNOG QISKIT IZLAZA
# =====================================================================

def check_quantum_recovery(quantum):

    probabilities = np.array(

        [

            [0.12, 0.23, 0.31],

            [0.71, 0.42, 0.13],

            [0.17, 0.19, 0.22],

            [0.04, 0.86, 0.55],

            [0.50, 0.50, 0.50]

        ],

        dtype=np.float64

    )

    angles = np.array(

        [

            0.17,

            math.pi - 0.22,

            0.31,

            -0.19

        ],

        dtype=np.float64

    )

    amplitudes = quantum.prepare_amplitudes(

        probabilities

    )

    vectorized = quantum.recover(

        amplitudes,

        angles

    )

    analytical, _ = (
        quantum_probability_and_gradient(

            amplitudes,

            angles

        )
    )

    require(

        np.allclose(

            vectorized,

            analytical,

            atol=1.0e-10,

            rtol=0.0

        ),

        "Qiskit operator i analiticka korekcija se ne slazu."

    )

    for index, row in enumerate(
        probabilities
    ):

        direct, _ = quantum.direct_statevector(

            row,

            angles

        )

        require(

            abs(
                direct -
                vectorized[index]
            ) < 1.0e-10,

            "Direktni Qiskit Statevector se ne slaze sa operatorom."

        )

    majority = quantum.recover(

        amplitudes,

        MAJORITY_ANGLES

    )

    a = probabilities[:, 0]

    b = probabilities[:, 1]

    c = probabilities[:, 2]

    expected_majority = (

        a * b +

        a * c +

        b * c -

        2.0 * a * b * c

    )

    require(

        np.allclose(

            majority,

            expected_majority,

            atol=1.0e-10,

            rtol=0.0

        ),

        "Neispravna verovatnoca vecinskog odgovora."

    )


# =====================================================================
# PROVERA NORMALIZACIJE I USLOVNIH MARGINA
# =====================================================================

def check_partition_and_marginals():

    probabilities = np.array(

        [

            0.11,

            0.32,

            0.18,

            0.25,

            0.09,

            0.61,

            0.43,

            0.16,

            0.38,

            0.21

        ],

        dtype=np.float64

    )

    odds = probability_to_odds(
        probabilities
    )

    cardinality = 4

    partition, marginals = (
        partition_and_marginals(

            odds[None, :],

            cardinality

        )
    )

    brute_partition = 0.0

    brute_marginals = np.zeros_like(
        odds
    )

    for combination in itertools.combinations(

        range(len(odds)),

        cardinality

    ):

        indices = np.asarray(

            combination,

            dtype=np.int64

        )

        mass = float(

            np.prod(
                odds[indices]
            )

        )

        brute_partition += mass

        brute_marginals[indices] += mass

    brute_marginals /= brute_partition

    require(

        math.isclose(

            float(partition[0]),

            brute_partition,

            rel_tol=1.0e-11,

            abs_tol=1.0e-11

        ),

        "Normalizacija se ne slaze sa enumeracijom."

    )

    require(

        np.allclose(

            marginals[0],

            brute_marginals,

            atol=1.0e-10,

            rtol=0.0

        ),

        "Uslovne margine se ne slazu sa enumeracijom."

    )


# =====================================================================
# PROVERA ANALITICKOG GRADIJENTA
# =====================================================================

def check_quantum_gradient(quantum):

    predictions = np.empty(

        (5, 9, 3),

        dtype=np.float64

    )

    for row in range(5):

        for number in range(9):

            for predictor in range(3):

                predictions[

                    row,

                    number,

                    predictor

                ] = (

                    0.08 +

                    0.025 *

                    (

                        (

                            3 * row +

                            5 * number +

                            7 * predictor

                        ) % 17

                    )

                )

    targets = np.zeros(

        (5, 9),

        dtype=np.float64

    )

    for row in range(5):

        indices = (

            np.arange(3) +

            row

        ) % 9

        targets[row, indices] = 1.0

    amplitudes = quantum.prepare_amplitudes(

        predictions

    )

    angles = np.array(

        [

            0.12,

            math.pi - 0.18,

            -0.21,

            0.09

        ],

        dtype=np.float64

    )

    _, analytical = quantum_loss_and_gradient(

        amplitudes,

        targets,

        angles,

        cardinality=3

    )

    numerical = np.empty_like(
        analytical
    )

    delta = 1.0e-6

    for index in range(N_SYNDROMES):

        plus = angles.copy()

        minus = angles.copy()

        plus[index] += delta

        minus[index] -= delta

        plus_probabilities = quantum.recover(

            amplitudes,

            plus

        )

        minus_probabilities = quantum.recover(

            amplitudes,

            minus

        )

        plus_loss = conditional_nll(

            plus_probabilities,

            targets,

            cardinality=3

        )

        minus_loss = conditional_nll(

            minus_probabilities,

            targets,

            cardinality=3

        )

        numerical[index] = (

            plus_loss -

            minus_loss

        ) / (

            2.0 * delta

        )

    require(

        np.allclose(

            analytical,

            numerical,

            atol=2.0e-6,

            rtol=2.0e-5

        ),

        "Analiticki gradijent se ne slaze sa numerickim."

    )


# =====================================================================
# PROVERA GLOBALNOG MAP MAKSIMUMA
# =====================================================================

def check_segment_map():

    log_odds = np.array(

        [

            1.80,

            1.96,

            2.13,

            2.41,

            2.12,

            -0.20,

            0.91,

            0.66,

            1.04,

            -0.11,

            0.48,

            0.37

        ],

        dtype=np.float64

    )

    cardinality = 6

    solution = exact_segment_map(

        log_odds,

        cardinality,

        4

    )

    brute_best = -math.inf

    brute_combination = None

    for combination in itertools.combinations(

        range(1, len(log_odds) + 1),

        cardinality

    ):

        if maximum_run(combination) > 4:

            continue

        indices = np.asarray(

            combination,

            dtype=np.int64

        ) - 1

        score = float(

            log_odds[indices].sum()

        )

        if score > brute_best:

            brute_best = score

            brute_combination = combination

    require(

        brute_combination is not None,

        "Kontrolna enumeracija nema maksimum."

    )

    require(

        abs(
            solution.score -
            brute_best
        ) < 1.0e-10,

        "Segmentni MAP se ne slaze sa enumeracijom."

    )

    require(

        maximum_run(
            solution.combination
        ) <= 4,

        "Segmentni MAP ima zabranjeni niz."

    )


# =====================================================================
# PROVERA HRONOLOGIJE
# =====================================================================

def check_temporal_causality():

    encoded = np.zeros(

        (32, N_NUMBERS),

        dtype=np.uint8

    )

    for row in range(len(encoded)):

        indices = (

            np.arange(DRAW_SIZE) +

            row * 3

        ) % N_NUMBERS

        encoded[row, indices] = 1

    original = build_temporal_predictions(
        encoded
    )

    changed = encoded.copy()

    changed[17:] = np.roll(

        changed[17:],

        shift=5,

        axis=1

    )

    modified = build_temporal_predictions(
        changed
    )

    require(

        np.array_equal(

            original[:17],

            modified[:17]

        ),

        "Buduci rezultat ulazi u ranije predikcije."

    )


# =====================================================================
# GR ANICNI SLUCAJEVI
# =====================================================================

def check_boundary_cases():

    odds = np.ones(

        (1, N_NUMBERS),

        dtype=np.float64

    )

    coefficient = float(

        elementary_symmetric(

            odds,

            DRAW_SIZE

        )[0]

    )

    expected = math.comb(

        N_NUMBERS,

        DRAW_SIZE

    )

    require(

        abs(
            coefficient -
            expected
        ) < 1.0e-8,

        "Neispravan kombinatorni granicni slucaj."

    )

    empty = elementary_symmetric(

        odds,

        0

    )[0]

    full = elementary_symmetric(

        odds,

        N_NUMBERS

    )[0]

    require(

        abs(empty - 1.0) < 1.0e-12,

        "Neispravan nulti kardinalitet."

    )

    require(

        abs(full - 1.0) < 1.0e-12,

        "Neispravan puni kardinalitet."

    )


def run_internal_checks(quantum):

    check_syndrome_circuit(
        quantum
    )

    check_quantum_recovery(
        quantum
    )

    check_partition_and_marginals()

    check_quantum_gradient(
        quantum
    )

    check_segment_map()

    check_temporal_causality()

    check_boundary_cases()


# =====================================================================
# REZULTATI
# =====================================================================

@dataclass
class DatasetResult:

    path: Path

    validation_nll: float

    test_nll: float

    uncorrected_nll: float

    majority_nll: float

    prediction: NextPrediction

    angles: np.ndarray

    data_signature: str

    model_signature: str


# =====================================================================
# OBRADA JEDNOG CSV FAJLA
# =====================================================================

def process_dataset(

    path,

    quantum

):

    print()

    print(

        path.name,

        flush=True

    )

    draws = load_csv(
        path
    )

    encoded = encode_draws(
        draws
    )

    temporal = build_temporal_predictions(

        encoded

    )

    # -------------------------------------------------------------
    # Poravnanje prelaza
    # -------------------------------------------------------------
    #
    # temporal[t] predvidja encoded[t+1].
    #
    # temporal[-1] predstavlja NEXT.
    #
    # -------------------------------------------------------------

    predictions = temporal[:-1]

    next_predictions = temporal[-1]

    targets = encoded[1:].astype(
        np.float64
    )

    n = len(targets)

    require(

        n == len(draws) - 1,

        "Nisu obuhvaceni svi istorijski prelazi."

    )

    amplitudes = quantum.prepare_amplitudes(

        predictions

    )

    next_amplitudes = quantum.prepare_amplitudes(

        next_predictions

    )

    train_end = int(

        n * TRAIN_FRACTION

    )

    validation_end = int(

        n *

        (

            TRAIN_FRACTION +

            VALIDATION_FRACTION

        )

    )

    require(

        0 < train_end < validation_end < n,

        "Neispravna hronoloska podela."

    )

    # =============================================================
    # 1. VALIDACIJA
    # =============================================================

    (

        selected_step,

        validation_nll,

        validation_scores

    ) = select_training_step(

        quantum,

        amplitudes[:train_end],

        targets[:train_end],

        amplitudes[
            train_end:validation_end
        ],

        targets[
            train_end:validation_end
        ]

    )

    print(

        f"VALIDACIJA | NLL {validation_nll:.8f}",

        flush=True

    )

    # =============================================================
    # 2. NEZAVISNI HRONOLOSKI TEST
    # =============================================================

    test_training = train_recovery(

        amplitudes[:validation_end],

        targets[:validation_end],

        (selected_step,)

    )

    test_angles = test_training[

        selected_step

    ].angles

    test_amplitudes = amplitudes[
        validation_end:
    ]

    test_targets = targets[
        validation_end:
    ]

    learned_probabilities = quantum.recover(

        test_amplitudes,

        test_angles

    )

    majority_probabilities = quantum.recover(

        test_amplitudes,

        MAJORITY_ANGLES

    )

    uncorrected_probabilities = quantum.recover(

        test_amplitudes,

        UNCORRECTED_ANGLES

    )

    test_nll = conditional_nll(

        learned_probabilities,

        test_targets

    )

    majority_nll = conditional_nll(

        majority_probabilities,

        test_targets

    )

    uncorrected_nll = conditional_nll(

        uncorrected_probabilities,

        test_targets

    )

    print(

        f"TEST       | NLL {test_nll:.8f}",

        flush=True

    )

    # =============================================================
    # 3. ZAVRSNO UCENJE
    # =============================================================
    #
    # Koriste se svi raspolozivi istorijski prelazi.
    #
    # Broj koraka optimizacije izabran je na validaciji.
    #
    # Ako je validacija izabrala nulti korak,
    # zadrzava se standardna vecinska korekcija.
    #
    # =============================================================

    final_training = train_recovery(

        amplitudes,

        targets,

        (selected_step,)

    )

    final_angles = final_training[

        selected_step

    ].angles

    # =============================================================
    # 4. NEXT
    # =============================================================

    prediction = predict_next(

        quantum,

        next_amplitudes,

        final_angles

    )

    print(

        "NEXT       | " +

        format_combination(
            prediction.combination
        ),

        flush=True

    )

    # =============================================================
    # DETALJNA DIJAGNOSTIKA
    # =============================================================

    if DETAILS:

        print()

        print(
            f"Istorijska kola: {len(draws)}"
        )

        print(
            f"Istorijski prelazi: {n}"
        )

        print(
            f"Trening: {train_end}"
        )

        print(
            f"Validacija: {validation_end - train_end}"
        )

        print(
            f"Test: {n - validation_end}"
        )

        print(
            f"Izabrani korak: {selected_step}"
        )

        print()

        print("POREDJENJE KOREKCIJA")

        print(

            f"Bez korekcije | NLL "

            f"{uncorrected_nll:.10f}"

        )

        print(

            f"Vecinska      | NLL "

            f"{majority_nll:.10f}"

        )

        print(

            f"Naucena       | NLL "

            f"{test_nll:.10f}"

        )

        print(

            f"Razlika prema vecinskoj: "

            f"{majority_nll - test_nll:+.10f}"

        )

        print(

            f"Razlika prema nekorigovanoj: "

            f"{uncorrected_nll - test_nll:+.10f}"

        )

        print()

        print("NAUCENI KVANTNI UGLOVI")

        for syndrome, angle in enumerate(
            final_angles
        ):

            delta = (

                angle -

                MAJORITY_ANGLES[syndrome]

            )

            print(

                f"S={syndrome:02b} | "

                f"Theta={angle:+.10f} | "

                f"Delta={delta:+.10f}"

            )

        print()

        print("NEXT SINDROMSKE MASE")

        mean_masses = (

            prediction.syndrome_masses.mean(

                axis=0

            )

        )

        for syndrome, mass in enumerate(
            mean_masses
        ):

            print(

                f"S={syndrome:02b} | "

                f"P={mass:.10f}"

            )

        print()

        print("NEXT NORMALIZACIJA")

        print(

            f"e7: "

            f"{prediction.partition:.12e}"

        )

        print(

            f"NEXT P: "

            f"{prediction.probability:.14e}"

        )

        print(

            f"NEXT log P: "

            f"{prediction.log_probability:.12f}"

        )

        print()

        print("NEXT KVANTNE PROCENE")

        for number in range(
            N_NUMBERS
        ):

            a, b, c = next_predictions[
                number
            ]

            corrected = (

                prediction.probabilities[
                    number
                ]

            )

            marginal = (

                prediction.conditional_marginals[
                    number
                ]

            )

            print(

                f"{number + 1:02d} | "

                f"A={a:.6f} | "

                f"B={b:.6f} | "

                f"C={c:.6f} | "

                f"Q={corrected:.6f} | "

                f"M={marginal:.6f}"

            )

        print()

        print("VALIDACIONI KORACI")

        for step, train_loss, validation_loss in (
            validation_scores
        ):

            print(

                f"Step={step:02d} | "

                f"Train={train_loss:.10f} | "

                f"Validation={validation_loss:.10f}"

            )

    data_signature = make_signature(

        encoded

    )

    model_signature = make_signature(

        final_angles,

        next_predictions,

        prediction.probabilities,

        prediction.syndrome_masses

    )

    return DatasetResult(

        path=path,

        validation_nll=validation_nll,

        test_nll=test_nll,

        uncorrected_nll=uncorrected_nll,

        majority_nll=majority_nll,

        prediction=prediction,

        angles=final_angles.copy(),

        data_signature=data_signature,

        model_signature=model_signature

    )


# =====================================================================
# PROVERA ISTIH NEXT REZULTATA
# =====================================================================

def verify_duplicate_predictions(results):

    for first, second in itertools.combinations(

        results,

        2

    ):

        a = first.prediction

        b = second.prediction

        if a.combination != b.combination:

            continue

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.path.name)

        print(second.path.name)

        if first.data_signature == second.data_signature:

            print(
                "Upozorenje: identicni ulazni podaci."
            )

            continue

        if first.model_signature == second.model_signature:

            print(
                "Upozorenje: razliciti ulazi daju identican model."
            )

            continue

        first_odds = probability_to_odds(

            a.probabilities

        )

        second_odds = probability_to_odds(

            b.probabilities

        )

        first_log = np.log(
            first_odds
        )

        second_log = np.log(
            second_odds
        )

        # Uslovna raspodela je nepromenjena ako se
        # svim logaritamskim odnosima doda ista konstanta.

        first_centered = (

            first_log -

            first_log.mean()

        )

        second_centered = (

            second_log -

            second_log.mean()

        )

        first_recheck = exact_segment_map(

            first_log,

            DRAW_SIZE,

            MAX_CONSECUTIVE

        )

        second_recheck = exact_segment_map(

            second_log,

            DRAW_SIZE,

            MAX_CONSECUTIVE

        )

        require(

            first_recheck.combination ==
            a.combination,

            "Prvi MAP rezultat nije ponovljiv."

        )

        require(

            second_recheck.combination ==
            b.combination,

            "Drugi MAP rezultat nije ponovljiv."

        )

        if (

            np.ptp(first_centered) < 1.0e-12

            or

            np.ptp(second_centered) < 1.0e-12

        ):

            print(
                "Upozorenje: degenerisana kvantna raspodela."
            )

            continue

        if np.allclose(

            first_centered,

            second_centered,

            atol=1.0e-12,

            rtol=1.0e-10

        ):

            print(
                "Upozorenje: iste uslovne raspodele."
            )

        else:

            print(
                "Razlicite sindromske raspodele daju isti MAP."
            )


# =====================================================================
# MAIN
# =====================================================================

def main():

    print(LINE)

    print("Quantum Repetition Codes V1")

    print("Three Temporal Predictors | Qiskit 5 Qubits")

    print("Adaptive Syndrome Recovery | Conditional NLL")

    print("Exact Normalization | Exact Segment MAP")

    print(

        LINE,

        flush=True

    )

    quantum = QuantumRepetitionCode()

    if RUN_INTERNAL_CHECKS:

        run_internal_checks(
            quantum
        )

    results = []

    for path in FILES:

        result = process_dataset(

            path,

            quantum

        )

        results.append(
            result
        )

    verify_duplicate_predictions(
        results
    )

    print()

    print(LINE)


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Repetition Codes V1
Three Temporal Predictors | Qiskit 5 Qubits
Adaptive Syndrome Recovery | Conditional NLL
Exact Normalization | Exact Segment MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.55158491
TEST       | NLL 16.55262952
NEXT       | 02 08 23 32 33 35 37

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.56724894
TEST       | NLL 16.56065168
NEXT       | 08 09 15 22 24 29 39

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.56733413
TEST       | NLL 16.56366578
NEXT       | 02 05 23 25 31 34 39

==================================================================
"""



"""
IBM koristi redundantno kodiranje, stabilizatore i sindrome grešaka.

Za NEXT izdvajam ideju učenja pouzdanosti međusobno različitih predikcija.
- Tri vremenska modela daju zasebne procene.
- Qiskit kodira njihove odgovore na tri kubita.
- Dva pomoćna kubita registruju sindrome neslaganja.
- Iz istorijskih rezultata učim kada treba korigovati pojedinačnu procenu.
- Korigovane kvantne amplitude učestvuju u formiranju zajedničke raspodele sedmorke.
Posebno proveravam da li naučena korekcija poboljšava NEXT model u odnosu na nekorigovane procene.


Primenjujem adaptaciju IBM Repetition Codes metode.
- Tri različita vremenska prediktora.
- Qiskit sa pet kubita, od kojih su dva pomoćna.
- Četiri sindroma neslaganja.
- Učenje četiri ugla kvantne korekcije minimizacijom NLL cele sedmorke.
- Egzaktna normalizacija i globalni MAP.
- Odvojena provera nekorigovanog modela, većinskog odlučivanja i naučene korekcije.
Kvantno kolo direktno određuje prediktivne verovatnoće. 
U pitanju je lokalna simulacija adaptiranog sindromskog dekodera.


Pregledao sam matematičku konstrukciju sindroma, kontrolisane rotacije, gradijent zajedničke raspodele i MAP dekoder. 
Ugrađene su i provere direktnog Qiskit Statevector izlaza, numeričkog gradijenta i iscrpne enumeracije na manjem prostoru. 


Hibridni Quantum + klasični modeli.

Kvantni deo:  Pet kubita, sindromi, kontrolisane rotacije	
Klasični deo: Tri statistička prediktora, Adam optimizacija, MAP
"""
