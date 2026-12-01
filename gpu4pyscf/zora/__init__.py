# Copyright 2021-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

'''ZORA (scalar and spin-orbit) relativistic treatment.

    mf = scf.RKS(mol, xc='pbe0').sfzora()      # 1-component scalar ZORA
    mf = scf.GKS(mol, xc='pbe0').zora()         # 2-component spin-orbit ZORA

Both attach lazily via module import side effects (sfzora._attach() /
zora._attach()), mirroring how density_fit()/sfx2c1e()/x2c1e() are wired
onto the SCF classes elsewhere in this package.
'''

from . import mapa
from . import sfzora
from . import zora

sfzora_fn = sfzora.sfzora
zora_fn = zora.zora
