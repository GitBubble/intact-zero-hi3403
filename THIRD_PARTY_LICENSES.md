# Third-Party Licenses & Attribution

All original source code in this repository (`src/`, `board/`, `docs/`) is licensed under the **MIT License** (see [`LICENSE`](LICENSE)), aligned with all upstream world-model dependencies below.

## Upstream Projects & Attributions

| Project | Repository | License | Usage in This Repository |
| :--- | :--- | :--- | :--- |
| **INTACT-JEPA** | `https://github.com/zju3dv/INTACT-JEPA` | `MIT` | Architecture & official checkpoint compatibility (`src/intact_official.py`). |
| **SADL** | `https://github.com/zju3dv/SADL` | `MIT` | SharedJEPA architecture & official checkpoint compatibility (`src/intact_official.py`, `src/build_v2_pico_oms.py`). |
| **stable-worldmodel** (`v0.1.0`) | `https://github.com/galilai-group/stable-worldmodel` | `MIT` | `src/pusht_sim.py` and `src/tworoom_sim.py` are standalone OpenCV/pymunk ports matching `stable_worldmodel/envs/{pusht,two_room}` geometry & physics. |
| **HiSilicon SVP_ACL Headers** | Board SDK / `HiSpark/Hi3403V100` | `Apache-2.0` | `board/intact_hi3403_runner.c` includes user-supplied `svp_acl*.h` at compile time on the target board; no proprietary binaries are checked into git. |

All upstream MIT copyright notices and permissions remain in full force for their respective works.
