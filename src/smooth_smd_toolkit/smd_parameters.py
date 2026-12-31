# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright 2023 The GPU4PySCF Authors. All Rights Reserved.
"""SMD parameters and Cartesian derivatives of the MNSol surface tensions."""

import functools

import numpy as np

from .smooth_cds_core import KC, B, Jet

__all__ = [
    "ELEMENTS",
    "KC",
    "PAR",
    "RAD",
    "SOLVENT_ALIASES",
    "B",
    "charge",
    "radii",
    "resolve_solvent",
    "solvent_db",
    "tensions",
]

PAR = {
    "sigma_water": {
        "H": 48.69,
        "C": 129.74,
        ("H", "C"): -60.77,
        ("C", "C"): -72.95,
        ("O", "C"): 68.69,
        ("N", "C"): -48.22,
        ("N", "C3"): 84.1,
        ("O", "N"): 121.98,
        "F": 38.18,
        "Cl": 9.82,
        "Br": -8.72,
        "S": -9.1,
        ("O", "P"): 68.85,
    },
    "sigma_n": {
        "C": 58.1,
        ("H", "C"): -36.37,
        ("C", "C"): -62.05,
        "O": -17.56,
        ("H", "O"): -19.39,
        ("O", "C"): -15.7,
        "N": 32.62,
        ("C", "N"): -99.76,
        "Cl": -24.31,
        "Br": -35.42,
        "S": -33.17,
        "Si": -18.04,
    },
    "sigma_alpha": {
        "C": 48.1,
        "O": 193.06,
        ("O", "C"): 95.99,
        ("C", "N"): 152.2,
        ("N", "C"): -41.0,
    },
    "sigma_beta": {"C": 32.87, "O": -43.79, ("O", "O"): -128.16, ("O", "N"): 79.13},
    "sigma_gamma": 0.35,
    "sigma_phi2": -4.19,
    "sigma_psi2": -6.68,
    "r_zz": {
        ("H", "C"): [1.55, 0.3],
        ("H", "O"): [1.55, 0.3],
        ("C", "H"): [1.55, 0.3],
        ("C", "C"): [1.84, 0.3],
        ("C", "N"): [1.84, 0.3],
        ("C", "O"): [1.84, 0.3],
        ("C", "F"): [1.84, 0.3],
        ("C", "P"): [2.2, 0.3],
        ("C", "S"): [2.2, 0.3],
        ("C", "Cl"): [2.1, 0.3],
        ("C", "Br"): [2.3, 0.3],
        ("C", "I"): [2.6, 0.3],
        ("N", "C"): [1.84, 0.3],
        ("N", "C3"): [1.225, 0.065],
        ("O", "C"): [1.33, 0.1],
        ("O", "N"): [1.5, 0.3],
        ("O", "O"): [1.8, 0.3],
        ("O", "P"): [2.1, 0.3],
    },
}

RAD = np.array(
    [
        1.6000000476837157,
        1.799999976158142,
        2.2200000524520873,
        1.9299999713897704,
        2.3199999570846557,
        2.1000000476837157,
        1.949999952316284,
        1.9199999809265136,
        1.8700000286102294,
        1.9399999618530273,
        2.6699999809265136,
        2.1300000190734862,
        2.240000033378601,
        2.4999999046325683,
        2.199999952316284,
        2.199999952316284,
        2.15,
        2.2799999952316283,
        3.15,
        2.709999942779541,
        2.5600000858306884,
        2.2700000047683715,
        2.1899999618530273,
        2.289999985694885,
        2.3700000286102294,
        2.340000057220459,
        2.3199999570846557,
        2.240000033378601,
        2.2600000143051147,
        2.4999999046325683,
        2.2700000047683715,
        2.509999895095825,
        2.250000023841858,
        2.299999976158142,
        2.250000023841858,
        2.4199999809265136,
        3.4299999713897704,
        2.890000009536743,
        2.590000057220459,
        2.2600000143051147,
        2.4699999332427978,
        2.4899999141693114,
        2.4899999141693114,
        2.4699999332427978,
        2.3500000476837157,
        2.4199999809265136,
        2.4299999713897704,
        2.699999952316284,
        2.3299999475479125,
        2.5700000762939452,
        2.459999942779541,
        2.459999942779541,
        2.3800000190734862,
        2.5600000858306884,
        3.830000066757202,
        3.080000066757202,
        2.8000000953674316,
        2.7499999046325683,
        2.7900001049041747,
        2.6899999618530273,
        2.759999895095825,
        2.6899999618530273,
        2.7299999237060546,
        2.769999885559082,
        2.6100000381469726,
        2.6899999618530273,
        2.5600000858306884,
        2.7499999046325683,
        2.6699999809265136,
        2.8200000762939452,
        2.6100000381469726,
        2.519999885559082,
        2.5700000762939452,
        2.4999999046325683,
        2.5700000762939452,
        2.5600000858306884,
        2.4199999809265136,
        2.4899999141693114,
        2.5700000762939452,
        2.4899999141693114,
        2.3600000381469726,
        2.4199999809265136,
        2.4699999332427978,
        2.3700000286102294,
        2.4199999809265136,
        2.6000000476837157,
        3.8800000190734862,
        3.2299999237060546,
        2.9999999046325683,
        2.769999885559082,
        2.830000066757202,
        2.8000000953674316,
        2.6100000381469726,
        2.830000066757202,
        2.840000057220459,
        2.8500000476837157,
        2.840000057220459,
        2.8500000476837157,
        2.8500000476837157,
        2.8500000476837157,
        2.8600000381469726,
        2.8600000381469726,
    ],
    dtype=float,
)

solvent_db = {
    "1,1,1-trichloroethane": [1.4379, 1.4313, 0.0, 0.09, 36.24, 7.0826, 0.0, 0.6],
    "1,1,2-trichloroethane": [1.4717, 1.4689, 0.13, 0.13, 48.97, 7.1937, 0.0, 0.6],
    "1,2,4-trimethylbenzene": [1.5048, 1.5024, 0.0, 0.19, 42.03, 2.3653, 0.667, 0.0],
    "1,2-dibromoethane": [1.5387, 1.5364, 0.1, 0.17, 56.93, 4.9313, 0.0, 0.5],
    "1,2-dichloroethane": [1.4448, 1.4425, 0.1, 0.11, 45.86, 10.125, 0.0, 0.5],
    "1,2-ethanediol": [1.4318, 1.4306, 0.58, 0.78, 69.07, 40.245, 0.0, 0.5],
    "1,4-dioxane": [1.4224, 1.4204, 0.0, 0.64, 47.14, 2.2099, 0.0, 0.0],
    "1-bromo-2-methylpropane": [1.4348, 1.4349, 0.0, 0.12, 34.69, 7.7792, 0.0, 0.2],
    "1-bromooctane": [1.4524, 1.45, 0.0, 0.12, 41.28, 5.0244, 0.0, 0.111],
    "1-bromopentane": [1.4447, 1.442, 0.0, 0.12, 38.7, 6.269, 0.0, 0.167],
    "1-bromopropane": [1.4343, 1.4315, 0.0, 0.12, 36.36, 8.0496, 0.0, 0.25],
    "1-butanol": [1.3993, 1.3971, 0.37, 0.48, 35.88, 17.332, 0.0, 0.0],
    "1-chlorohexane": [1.4199, -1, 0.0, 0.1, 37.03, 5.9491, 0.0, 0.143],
    "1-chloropentane": [1.4127, 1.4104, 0.0, 0.1, 35.12, 6.5022, 0.0, 0.167],
    "1-chloropropane": [1.3879, 1.3851, 0.0, 0.1, 30.66, 8.3548, 0.0, 0.25],
    "1-decanol": [1.4372, 1.4353, 0.37, 0.48, 41.04, 7.5305, 0.0, 0.0],
    "1-fluorooctane": [1.3935, 1.3927, 0.0, 0.1, 33.92, 3.89, 0.0, 0.111],
    "1-heptanol": [1.4249, 1.4224, 0.37, 0.48, 38.5, 11.321, 0.0, 0.0],
    "1-hexanol": [1.4178, 1.4162, 0.37, 0.48, 37.15, 12.51, 0.0, 0.0],
    "1-hexene": [1.3837, 1.385, 0.0, 0.07, 25.76, 2.0717, 0.0, 0.0],
    "1-hexyne": [1.3989, 1.3957, 0.12, 0.1, 28.79, 2.615, 0.0, 0.0],
    "1-iodobutane": [1.5001, 1.4958, 0.0, 0.15, 40.65, 6.173, 0.0, 0.0],
    "1-iodohexadecane": [1.4806, -1, 0.0, 0.15, 46.48, 3.5338, 0.0, 0.0],
    "1-iodopentane": [1.4959, -1, 0.0, 0.15, 41.56, 5.6973, 0.0, 0.0],
    "1-iodopropane": [1.5058, 1.5027, 0.0, 0.15, 41.45, 6.9626, 0.0, 0.0],
    "1-nitropropane": [1.4018, 1.3996, 0.0, 0.31, 43.32, 23.73, 0.0, 0.0],
    "1-nonanol": [1.4333, 1.4319, 0.37, 0.48, 40.14, 8.5991, 0.0, 0.0],
    "1-octanol": [1.4295, 1.4279, 0.37, 0.48, 39.01, 9.8629, 0.0, 0.0],
    "1-pentanol": [1.4101, 1.408, 0.37, 0.48, 36.5, 15.13, 0.0, 0.0],
    "1-pentene": [1.3715, 1.3684, 0.0, 0.07, 22.24, 1.9905, 0.0, 0.0],
    "1-propanol": [1.385, 1.3837, 0.37, 0.48, 33.57, 20.524, 0.0, 0.0],
    "2,2,2-trifluoroethanol": [1.2907, -1, 0.57, 0.25, 42.02, 26.726, 0.0, 0.5],
    "2,2,4-trimethylpentane": [1.3915, 1.3889, 0.0, 0.0, 26.38, 1.9358, 0.0, 0.0],
    "2,4-dimethylpentane": [1.3815, 1.3788, 0.0, 0.0, 25.42, 1.8939, 0.0, 0.0],
    "2,4-dimethylpyridine": [1.501, 1.4985, 0.0, 0.63, 46.86, 9.4176, 0.625, 0.0],
    "2,6-dimethylpyridine": [1.4953, 1.4952, 0.0, 0.63, 44.64, 7.1735, 0.625, 0.0],
    "2-bromopropane": [1.4251, 1.4219, 0.0, 0.14, 33.46, 9.361, 0.0, 0.25],
    "2-butanol": [1.3978, 1.3949, 0.33, 0.56, 32.44, 15.944, 0.0, 0.0],
    "2-chlorobutane": [1.3971, 1.3941, 0.0, 0.12, 31.1, 8.393, 0.0, 0.2],
    "2-heptanone": [1.4088, 1.4073, 0.0, 0.51, 37.6, 11.658, 0.0, 0.0],
    "2-hexanone": [1.4007, 1.3987, 0.0, 0.51, 36.63, 14.136, 0.0, 0.0],
    "2-methoxyethanol": [1.4024, 1.4003, 0.3, 0.84, 44.39, 17.2, 0.0, 0.0],
    "2-methyl-1-propanol": [1.3955, 1.3938, 0.37, 0.48, 32.38, 16.777, 0.0, 0.0],
    "2-methyl-2-propanol": [1.3878, 1.3852, 0.31, 0.6, 28.73, 12.47, 0.0, 0.0],
    "2-methylpentane": [1.3715, 1.3687, 0.0, 0.0, 24.3, 1.89, 0.0, 0.0],
    "2-methylpyridine": [1.4957, 1.4984, 0.0, 0.58, 47.5, 9.9533, 0.714, 0.0],
    "2-nitropropane": [1.3944, 1.3923, 0.0, 0.33, 42.16, 25.654, 0.0, 0.0],
    "2-octanone": [1.4151, 1.4133, 0.0, 0.51, 37.29, 9.4678, 0.0, 0.0],
    "2-pentanone": [1.3895, 1.3885, 0.0, 0.51, 33.46, 15.2, 0.0, 0.0],
    "2-propanol": [1.3776, 1.3752, 0.33, 0.56, 30.13, 19.264, 0.0, 0.0],
    "2-propen-1-ol": [1.4135, 0.0, 0.38, 0.48, 36.39, 19.011, 0.0, 0.0],
    "E-2-pentene": [1.3793, 1.3761, 0.0, 0.07, 23.62, 2.051, 0.0, 0.0],
    "3-methylpyridine": [1.504, 1.5043, 0.0, 0.54, 49.61, 11.645, 0.714, 0.0],
    "3-pentanone": [1.3924, 1.3905, 0.0, 0.51, 35.61, 16.78, 0.0, 0.0],
    "4-heptanone": [1.4069, 1.4045, 0.0, 0.51, 35.98, 12.257, 0.0, 0.0],
    "4-methyl-2-pentanone": [1.3962, 1.394, 0.0, 0.51, 33.83, 12.887, 0.0, 0.0],
    "4-methylpyridine": [1.5037, 1.503, 0.0, 0.54, 50.17, 11.957, 0.714, 0.0],
    "5-nonanone": [1.4195, 0.0, 0.0, 0.51, 37.83, 10.6, 0.0, 0.0],
    "acetic acid": [1.372, 1.3698, 0.61, 0.44, 39.01, 6.2528, 0.0, 0.0],
    "acetone": [1.3588, 1.3559, 0.04, 0.49, 33.77, 20.493, 0.0, 0.0],
    "acetonitrile": [1.3442, 1.3416, 0.07, 0.32, 41.25, 35.688, 0.0, 0.0],
    "acetophenone": [1.5372, 1.5321, 0.0, 0.48, 56.19, 17.44, 0.667, 0.0],
    "aniline": [1.5863, 1.5834, 0.26, 0.41, 60.62, 6.8882, 0.857, 0.0],
    "anisole": [1.5174, 1.5143, 0.0, 0.29, 50.52, 4.2247, 0.75, 0.0],
    "benzaldehyde": [1.5463, 1.5433, 0.0, 0.39, 54.69, 18.22, 0.857, 0.0],
    "benzene": [1.5011, 1.4972, 0.0, 0.14, 40.62, 2.2706, 1.0, 0.0],
    "benzonitrile": [1.5289, 1.5257, 0.0, 0.33, 55.83, 25.592, 0.75, 0.0],
    "benzylalcohol": [1.5396, 1.5384, 0.33, 0.56, 52.96, 12.457, 0.75, 0.0],
    "bromobenzene": [1.5597, 1.5576, 0.0, 0.09, 50.72, 5.3954, 0.857, 0.143],
    "bromoethane": [1.4239, 1.4187, 0.0, 0.12, 34.0, 9.01, 0.0, 0.333],
    "bromoform": [1.6005, 1.5956, 0.15, 0.06, 64.58, 4.2488, 0.0, 0.75],
    "butanal": [1.3843, 1.3766, 0.0, 0.45, 35.06, 13.45, 0.0, 0.0],
    "butanoic acid": [1.398, 1.3958, 0.6, 0.45, 37.49, 2.9931, 0.0, 0.0],
    "butanone": [1.3788, 1.3764, 0.0, 0.51, 34.5, 18.246, 0.0, 0.0],
    "butanonitrile": [1.3842, 1.382, 0.0, 0.36, 38.75, 24.291, 0.0, 0.0],
    "butylethanoate": [1.3941, 1.3923, 0.0, 0.45, 35.81, 4.9941, 0.0, 0.0],
    "butylamine": [1.4031, 1.3987, 0.16, 0.61, 33.74, 4.6178, 0.0, 0.0],
    "n-butylbenzene": [1.4898, 1.4874, 0.0, 0.15, 41.33, 2.36, 0.6, 0.0],
    "sec-butylbenzene": [1.4895, 1.4878, 0.0, 0.16, 40.35, 2.3446, 0.6, 0.0],
    "tert-butylbenzene": [1.4927, 1.4902, 0.0, 0.16, 39.78, 2.3447, 0.6, 0.0],
    "carbon disulfide": [1.6319, 1.6241, 0.0, 0.07, 45.45, 2.6105, 0.0, 0.0],
    "carbon tetrachloride": [1.4601, 1.4574, 0.0, 0.0, 38.04, 2.228, 0.0, 0.8],
    "chlorobenzene": [1.5241, 1.5221, 0.0, 0.07, 47.48, 5.6968, 0.857, 0.143],
    "chloroform": [1.4459, 1.4431, 0.15, 0.02, 38.39, 4.7113, 0.0, 0.75],
    "a-chlorotoluene": [1.5391, 0.0, 0.0, 0.33, 53.04, 6.7175, 0.75, 0.125],
    "o-chlorotoluene": [1.5268, 1.5233, 0.0, 0.07, 47.43, 4.6331, 0.75, 0.125],
    "m-cresol": [1.5438, 1.5394, 0.57, 0.34, 51.37, 12.44, 0.75, 0.0],
    "o-cresol": [1.5361, 1.5399, 0.52, 0.3, 53.11, 6.76, 0.75, 0.0],
    "cyclohexane": [1.4266, 1.4235, 0.0, 0.0, 35.48, 2.0165, 0.0, 0.0],
    "cyclohexanone": [1.4507, 1.4507, 0.0, 0.56, 49.76, 15.619, 0.0, 0.0],
    "cyclopentane": [1.4065, 1.4036, 0.0, 0.0, 31.49, 1.9608, 0.0, 0.0],
    "cyclopentanol": [1.453, -1, 0.32, 0.56, 46.8, 16.989, 0.0, 0.0],
    "cyclopentanone": [1.4366, 1.4347, 0.0, 0.52, 47.21, 13.58, 0.0, 0.0],
    "decalin (cis/trans mixture)": [1.4753, 1.472, 0.0, 0.0, 43.82, 2.196, 0.0, 0.0],
    "cis-decalin": [1.481, 1.4788, 0.0, 0.0, 45.45, 2.2139, 0.0, 0.0],
    "n-decane": [1.4102, 1.4094, 0.0, 0.0, 33.64, 1.9846, 0.0, 0.0],
    "dibromomethane": [1.542, 1.5389, 0.1, 0.1, 56.21, 7.2273, 0.0, 0.667],
    "butylether": [1.3992, 1.3968, 0.0, 0.45, 35.98, 3.0473, 0.0, 0.0],
    "o-dichlorobenzene": [1.5515, 1.5491, 0.0, 0.04, 52.72, 9.9949, 0.75, 0.25],
    "E-1,2-dichloroethene": [1.4454, 1.4435, 0.09, 0.05, 37.13, 2.14, 0.0, 0.5],
    "Z-1,2-dichloroethene": [1.449, 1.4461, 0.11, 0.05, 39.8, 9.2, 0.0, 0.5],
    "dichloromethane": [1.4242, 1.4212, 0.1, 0.05, 39.15, 8.93, 0.0, 0.667],
    "diethylether": [1.3526, 1.3496, 0.0, 0.41, 23.96, 4.24, 0.0, 0.0],
    "diethylsulfide": [1.443, 1.4401, 0.0, 0.32, 35.36, 5.723, 0.0, 0.0],
    "diethylamine": [1.3864, 1.3825, 0.08, 0.69, 28.57, 3.5766, 0.0, 0.0],
    "diiodomethane": [1.7425, 1.738, 0.05, 0.23, 95.25, 5.32, 0.0, 0.0],
    "diisopropyl ether": [1.3679, 1.3653, 0.0, 0.41, 24.86, 3.38, 0.0, 0.0],
    "cis-1,2-dimethylcyclohexane": [1.436, 1.4336, 0.0, 0.0, 36.28, 2.06, 0.0, 0.0],
    "dimethyldisulfide": [1.5289, 1.522, 0.0, 0.28, 48.06, 9.6, 0.0, 0.0],
    "N,N-dimethylacetamide": [1.438, 1.4358, 0.0, 0.78, 47.62, 37.781, 0.0, 0.0],
    "N,N-dimethylformamide": [1.4305, 1.428, 0.0, 0.74, 49.56, 37.219, 0.0, 0.0],
    "dimethylsulfoxide": [1.4783, 1.4783, 0.0, 0.88, 61.78, 46.826, 0.0, 0.0],
    "diphenylether": [1.5787, -1, 0.0, 0.2, 38.5, 3.73, 0.923, 0.0],
    "dipropylamine": [1.405, 1.4018, 0.08, 0.69, 32.11, 2.9112, 0.0, 0.0],
    "n-dodecane": [1.4216, 1.4151, 0.0, 0.0, 35.85, 2.006, 0.0, 0.0],
    "ethanethiol": [1.431, 1.4278, 0.0, 0.24, 33.22, 6.667, 0.0, 0.0],
    "ethanol": [1.3611, 1.3593, 0.37, 0.48, 31.62, 24.852, 0.0, 0.0],
    "ethylethanoate": [1.3723, 1.3704, 0.0, 0.45, 33.67, 5.9867, 0.0, 0.0],
    "ethylmethanoate": [1.3599, 1.3575, 0.0, 0.38, 33.36, 8.331, 0.0, 0.0],
    "ethylphenylether": [1.5076, 1.5254, 0.0, 0.32, 46.65, 4.1797, 0.667, 0.0],
    "ethylbenzene": [1.4959, 1.4932, 0.0, 0.15, 41.38, 2.4339, 0.75, 0.0],
    "fluorobenzene": [1.4684, 1.4629, 0.0, 0.1, 38.37, 5.42, 0.857, 0.143],
    "formamide": [1.4472, 1.4468, 0.62, 0.6, 82.08, 108.94, 0.0, 0.0],
    "formicacid": [1.3714, 1.3693, 0.75, 0.38, 53.44, 51.1, 0.0, 0.0],
    "n-heptane": [1.3878, 1.3855, 0.0, 0.0, 28.28, 1.9113, 0.0, 0.0],
    "n-hexadecane": [1.4345, 1.4325, 0.0, 0.0, 38.93, 2.0402, 0.0, 0.0],
    "n-hexane": [1.3749, 1.3722, 0.0, 0.0, 25.75, 1.8819, 0.0, 0.0],
    "hexanoicacid": [1.4163, 1.4146, 0.6, 0.45, 39.65, 2.6, 0.0, 0.0],
    "iodobenzene": [1.62, 1.6172, 0.0, 0.12, 55.72, 4.547, 0.857, 0.0],
    "iodoethane": [1.5133, 1.51, 0.0, 0.15, 40.96, 7.6177, 0.0, 0.0],
    "iodomethane": [1.538, 1.527, 0.0, 0.13, 43.67, 6.865, 0.0, 0.0],
    "isopropylbenzene": [1.4915, 1.4889, 0.0, 0.16, 39.85, 2.3712, 0.667, 0.0],
    "p-isopropyltoluene": [1.4909, 1.4885, 0.0, 0.19, 38.34, 2.2322, 0.6, 0.0],
    "mesitylene": [1.4994, 1.4968, 0.0, 0.19, 39.65, 2.265, 0.667, 0.0],
    "methanol": [1.3288, 1.3265, 0.43, 0.47, 31.77, 32.613, 0.0, 0.0],
    "methylbenzoate": [1.5164, 1.5146, 0.0, 0.46, 53.5, 6.7367, 0.6, 0.0],
    "methylbutanoate": [1.3878, 1.3847, 0.0, 0.45, 35.44, 5.5607, 0.0, 0.0],
    "methylethanoate": [1.3614, 1.3589, 0.0, 0.45, 35.59, 6.8615, 0.0, 0.0],
    "methylmethanoate": [1.3433, 1.3415, 0.0, 0.38, 35.06, 8.8377, 0.0, 0.0],
    "methylpropanoate": [1.3775, 1.3742, 0.0, 0.45, 35.18, 6.0777, 0.0, 0.0],
    "N-methylaniline": [1.5684, 1.5681, 0.17, 0.43, 53.11, 5.96, 0.75, 0.0],
    "methylcyclohexane": [1.4231, 1.4206, 0.0, 0.0, 33.52, 2.024, 0.0, 0.0],
    "N-methylformamide(E/Zmixture)": [
        1.4319,
        1.431,
        0.4,
        0.55,
        55.44,
        181.56,
        0.0,
        0.0,
    ],
    "nitrobenzene": [1.5562, 1.503, 0.0, 0.28, 57.54, 34.809, 0.667, 0.0],
    "nitroethane": [1.3917, 1.3897, 0.02, 0.33, 46.25, 28.29, 0.0, 0.0],
    "nitromethane": [1.3817, 1.3796, 0.06, 0.31, 52.58, 36.562, 0.0, 0.0],
    "o-nitrotoluene": [1.545, 1.5474, 0.0, 0.27, 59.12, 25.669, 0.6, 0.0],
    "n-nonane": [1.4054, 1.4031, 0.0, 0.0, 32.21, 1.9605, 0.0, 0.0],
    "n-octane": [1.3974, 1.3953, 0.0, 0.0, 30.43, 1.9406, 0.0, 0.0],
    "n-pentadecane": [1.4315, 1.4298, 0.0, 0.0, 38.34, 2.0333, 0.0, 0.0],
    "pentanal": [1.3944, 1.3917, 0.0, 0.4, 36.62, 10.0, 0.0, 0.0],
    "n-pentane": [1.3575, 1.3547, 0.0, 0.0, 22.3, 1.8371, 0.0, 0.0],
    "pentanoic acid": [1.4085, 1.406, 0.6, 0.45, 38.4, 2.6924, 0.0, 0.0],
    "pentyl ethanoate": [1.4023, -1.0, 0.0, 0.45, 36.23, 4.7297, 0.0, 0.0],
    "pentylamine": [1.448, 1.4093, 0.16, 0.61, 35.54, 4.201, 0.0, 0.0],
    "perfluorobenzene": [1.3777, 1.3761, 0.0, 0.0, 31.74, 2.029, 0.5, 0.5],
    "propanal": [1.3636, 1.3593, 0.0, 0.45, 32.48, 18.5, 0.0, 0.0],
    "propanoic acid": [1.3869, 1.3848, 0.6, 0.45, 37.71, 3.44, 0.0, 0.0],
    "propanonitrile": [1.3655, 1.3633, 0.02, 0.36, 38.5, 29.324, 0.0, 0.0],
    "propyl ethanoate": [1.3842, 1.3822, 0.0, 0.45, 34.26, 5.5205, 0.0, 0.0],
    "propylamine": [1.387, 1.3851, 0.16, 0.61, 31.31, 4.9912, 0.0, 0.0],
    "pyridine": [1.5095, 1.5073, 0.0, 0.52, 52.62, 12.978, 0.833, 0.0],
    "tetrachloroethene": [1.5053, 1.5055, 0.0, 0.0, 45.19, 2.268, 0.0, 0.667],
    "tetrahydrofuran": [1.405, 1.4044, 0.0, 0.48, 39.44, 7.4257, 0.0, 0.0],
    "tetrahydrothiophene-S,S-dioxide": [
        1.4833,
        -1.0,
        0.0,
        0.88,
        87.49,
        43.962,
        0.0,
        0.0,
    ],
    "tetralin": [1.5413, 1.5392, 0.0, 0.19, 47.74, 2.771, 0.6, 0.0],
    "thiophene": [1.5289, 1.5268, 0.0, 0.15, 44.16, 2.727, 0.8, 0.0],
    "thiophenol": [1.5893, 1.58, 0.09, 0.16, 55.24, 4.2728, 0.857, 0.0],
    "toluene": [1.4961, 1.4936, 0.0, 0.14, 40.2, 2.3741, 0.857, 0.0],
    "trans-decalin": [1.4695, 1.4671, 0.0, 0.0, 42.19, 2.1781, 0.0, 0.0],
    "tributylphosphate": [1.4224, 1.4215, 0.0, 1.21, 27.55, 8.1781, 0.0, 0.0],
    "trichloroethene": [1.4773, 1.4556, 0.08, 0.03, 41.45, 3.422, 0.0, 0.6],
    "triethylamine": [1.401, 1.398, 0.0, 0.79, 29.1, 2.3832, 0.0, 0.0],
    "n-undecane": [1.4398, 1.4151, 0.0, 0.0, 34.85, 1.991, 0.0, 0.0],
    "water": [1.3328, 1.3323, 0.82, 0.35, -1.0, 78.355, -1.0, -1.0],
    "xylene (mixture)": [1.4995, 1.4969, 0.0, 0.16, 41.38, 2.3879, 0.75, 0.0],
    "m-xylene": [1.4972, 1.4946, 0.0, 0.16, 40.98, 2.3478, 0.75, 0.0],
    "o-xylene": [1.5055, 1.5029, 0.0, 0.16, 42.83, 2.5454, 0.75, 0.0],
    "p-xylene": [1.4958, 1.4932, 0.0, 0.16, 40.32, 2.2705, 0.75, 0.0],
    "": [0, 0, 0, 0, 0, 0, 0, 0],
}

ELEMENTS = [
    "X",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
]

SOLVENT_ALIASES = {
    "dma": "N,N-dimethylacetamide",
    "dmac": "N,N-dimethylacetamide",
    "dmf": "N,N-dimethylformamide",
    "dmso": "dimethylsulfoxide",
    "thf": "tetrahydrofuran",
    "meoh": "methanol",
    "etoh": "ethanol",
    "mecn": "acetonitrile",
    "ch3cn": "acetonitrile",
    "ch2cl2": "dichloromethane",
    "dcm": "dichloromethane",
    "chcl3": "chloroform",
    "h2o": "water",
}
_NAMES = {name.casefold(): name for name in solvent_db if name}


def resolve_solvent(solvent):
    """Resolve a named solvent or abbreviation to its SMD table key."""
    if isinstance(solvent, str):
        key = solvent.strip().casefold()
        if key in _NAMES:
            return _NAMES[key]
        if key in SOLVENT_ALIASES:
            return SOLVENT_ALIASES[key]
    raise ValueError(f"Unknown solvent {solvent!r}; see solvent_db for valid names")


def charge(symbol):
    try:
        index = ELEMENTS.index(symbol.strip().capitalize())
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"Unsupported SMD element: {symbol!r}") from exc
    if index == 0 or index > len(RAD):
        raise ValueError(f"Unsupported SMD element: {symbol}")
    return index


def tensions(symbols, x, solvent, order=2):
    """MNSOL sigma_i + sigma_M, cal/mol/A^2, derivatives wrt Angstrom."""
    solvent = resolve_solvent(solvent)
    x = np.asarray(x, dtype=float)
    if order not in (0, 1, 2):
        raise ValueError("Expected derivative order 0, 1 or 2")
    symbols = [ELEMENTS[charge(s)] for s in symbols]
    n = len(symbols)
    if x.shape != (n, 3) or not np.isfinite(x).all():
        raise ValueError("Invalid coordinates")
    for i in range(n):
        if np.any(np.linalg.norm(x[:i] - x[i], axis=1) < 1e-12):
            raise ValueError("Coincident atom centres")
    dim = 3 * n if order else 0

    def zero(v=0, dim=dim):
        return Jet(
            v, np.zeros(dim), np.zeros((dim, dim)) if order == 2 else np.zeros((0, 0))
        )

    desc = solvent_db[solvent]
    sn, _, a, b, gamma, _, phi, psi = desc
    water = solvent.lower() == "water"

    # Promote the original Fortran default-REAL parameters from float32 to float64.
    def coef(key):
        if water:
            return float(np.float32(PAR["sigma_water"].get(key, 0.0)))
        return sum(
            float(np.float32(PAR["sigma_" + k].get(key, 0.0))) * v
            for k, v in [("n", sn), ("alpha", a), ("beta", b)]
        )

    molecular = (
        0
        if water
        else sum(
            float(np.float32(c)) * v
            for c, v in [
                (PAR["sigma_gamma"], gamma),
                (PAR["sigma_phi2"], phi**2),
                (PAR["sigma_psi2"], psi**2),
            ]
        )
    )

    @functools.lru_cache(None)
    def sw(i, j, key):
        r, dr = PAR["r_zz"].get(key, (0.0, 0.0))
        # SMXCDS's N-C coordination uses RKKVAL(C,O)=1.84, width .30,
        # unlike the special direct O-C switch (1.33, .10).
        dvec = x[i] - x[j]
        d = np.linalg.norm(dvec)
        q = d - r - dr
        if dr == 0 or q >= 0:
            return None
        val = np.exp(dr / q)
        g = h = None
        if order:
            first = -val * dr / q**2
            u = dvec / d
            g = first * u
            if order == 2:
                second = val * (dr**2 / q**4 + 2 * dr / q**3)
                uu = np.outer(u, u)
                h = second * uu + first / d * (np.eye(3) - uu)
        return val, g, h

    def add_pair(total, i, j, block):
        val, g, h = block
        total.v += val
        if order:
            a, b = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
            total.g[a] += g
            total.g[b] -= g
            if order == 2:
                total.h[a, a] += h
                total.h[b, b] += h
                total.h[a, b] -= h
                total.h[b, a] -= h

    def count(i, el, key=None):
        total = zero()
        for j, s in enumerate(symbols):
            if i != j and s == el:
                block = sw(i, j, key or (symbols[i], el))
                if block is not None:
                    add_pair(total, i, j, block)
        return total

    def nitrogen_coordination(i):
        total = zero()
        for j, s in enumerate(symbols):
            if s != "C" or (nc := sw(i, j, ("N", "C"))) is None:
                continue
            # Differentiate the product on this carbon's local coordinates.
            neighbors = [
                (k, block)
                for k, el in enumerate(symbols)
                if k not in (i, j) and (block := sw(j, k, ("C", el))) is not None
            ]
            if not neighbors:
                continue
            atoms = [i, j] + [k for k, _ in neighbors]
            size = 3 * len(atoms) if order else 0
            bond, environment = zero(dim=size), zero(dim=size)
            add_pair(bond, 0, 1, nc)
            for k, (_, block) in enumerate(neighbors, 2):
                add_pair(environment, 1, k, block)
            term = bond * environment**2
            total.v += term.v
            if order:
                idx = (3 * np.array(atoms)[:, None] + np.arange(3)).ravel()
                total.g[idx] += term.g
                if order == 2:
                    total.h[np.ix_(idx, idx)] += term.h
        return total

    out = []
    for i, s in enumerate(symbols):
        t = zero(coef(s) + molecular)
        if s == "H":
            t = t + coef(("H", "C")) * count(i, "C") + coef(("H", "O")) * count(i, "O")
        if s == "C":
            t = (
                t
                + coef(("C", "C")) * count(i, "C")
                + coef(("C", "N")) * count(i, "N") ** 2
            )
        if s == "O":
            t = t + sum(
                (coef(("O", a)) * count(i, a) for a in ["C", "N", "O", "P"]), zero()
            )
        if s == "N":
            cn = nitrogen_coordination(i)
            t = (
                t
                + coef(("N", "C")) * cn**1.3
                + coef(("N", "C3")) * count(i, "C", ("N", "C3"))
            )
        out.append(t)
    return out


def radii(symbols):
    indices = []
    for i, symbol in enumerate(symbols):
        try:
            indices.append(charge(symbol) - 1)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported SMD element {symbol!r} at atom index {i}"
            ) from exc
    return RAD[indices]
