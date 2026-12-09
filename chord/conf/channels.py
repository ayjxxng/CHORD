"""Channel-name vocabulary for the coordinate-conditioned channel embedding.

The first 90 entries are reproduced from the LUNA reference implementation
(Apache-2.0, see header below). The remaining entries extend the vocabulary to
cover channels present in the corpora used here but absent from that list.
"""

# *----------------------------------------------------------------------------*
# * The BASE_CHANNEL_NAMES list below is derived from:                          *
# * Copyright (C) 2025 ETH Zurich, Switzerland                                  *
# * SPDX-License-Identifier: Apache-2.0                                         *
# *                                                                             *
# * Licensed under the Apache License, Version 2.0 (the "License");             *
# * you may not use this file except in compliance with the License.            *
# * You may obtain a copy of the License at                                     *
# *                                                                             *
# * http://www.apache.org/licenses/LICENSE-2.0                                  *
# *                                                                             *
# * Unless required by applicable law or agreed to in writing, software         *
# * distributed under the License is distributed on an "AS IS" BASIS,           *
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.    *
# * See the License for the specific language governing permissions and         *
# * limitations under the License.                                              *
# * Modified for CHORD.                                                         *
# *----------------------------------------------------------------------------*

BASE_CHANNEL_NAMES = [
    'A1-T3', 'AF3', 'AF4', 'C1', 'C2', 'C3', 'C3-CZ', 'C3-P3', 'C4', 'C4-P4', 'C4-T4',
    'C5', 'C6', 'CB1', 'CB2', 'CP1', 'CP2', 'CP3', 'CP4', 'CP5', 'CP6', 'CPZ', 'CZ',
    'CZ-C4', 'F1', 'F10', 'F2', 'F3', 'F3-C3', 'F4', 'F4-C4', 'F5', 'F6', 'F7', 'F7-T3',
    'F8', 'F8-T4', 'F9', 'FC1', 'FC2', 'FC3', 'FC4', 'FC5', 'FC6', 'FCZ', 'FP1',
    'FP1-F3', 'FP1-F7', 'FP2', 'FP2-F4', 'FP2-F8', 'FPZ', 'FT7', 'FT8', 'FZ', 'O1',
    'O2', 'OZ', 'P1', 'P2', 'P3', 'P3-O1', 'P4', 'P4-O2', 'P5', 'P6', 'P7', 'P8', 'PO3',
    'PO4', 'PO5', 'PO6', 'PO7', 'PO8', 'POZ', 'PZ', 'T3', 'T3-C3', 'T3-T5', 'T4',
    'T4-A2', 'T4-T6', 'T5', 'T5-O1', 'T6', 'T6-O2', 'T7', 'T8', 'TP7', 'TP8',
]

# Additional channel names appended at indices 90+.
EXTRA_CHANNEL_NAMES = [
    'A1', 'A2', 'M1', 'M2', 'A2-A1', 'T1', 'T2', 'T9', 'T10', 'P9', 'P10', 'AF7', 'AF8',
    'AFZ', 'IZ', 'PO1', 'PO2', 'FT9', 'FT10', 'PO9', 'PO10', 'TP9', 'TP10', 'HEOL',
    'HEOR', 'CCP1', 'CCP2', 'CCP3', 'CCP4', 'CCP5', 'CCP6', 'FCC1', 'FCC2', 'FCC3',
    'FCC4', 'FCC5', 'FCC6', 'FFT7', 'FFT8', 'TTP7', 'TTP8', 'F7-T7', 'T7-P7', 'P7-O1',
    'FZ-CZ', 'CZ-PZ', 'F8-T8', 'T8-P8', 'P8-O2', 'PZ-OZ', 'T7-C3', 'C4-T8', 'F4-M1',
    'C4-M1', 'O2-M1', 'F3-M2', 'C3-M2', 'O1-M2', 'F4-A1', 'C4-A1', 'O2-A1', 'F3-A2',
    'C3-A2', 'O1-A2', 'FPZ-CZ', 'FTT7', 'FTT8',
]

CHANNEL_NAMES = BASE_CHANNEL_NAMES + [
    name for name in EXTRA_CHANNEL_NAMES if name not in set(BASE_CHANNEL_NAMES)
]

CHANNEL_NAME_TO_IDX = {name: idx for idx, name in enumerate(CHANNEL_NAMES)}
NUM_CHANNEL_NAMES = len(CHANNEL_NAMES)

POSITION_PROXIES = {
    'T1': 'FT9',
    'T2': 'FT10',
    'CB1': 'I1',
    'CB2': 'I2',
}

