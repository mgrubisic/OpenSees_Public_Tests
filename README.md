# OpenSees Public Tests

A repository for sharing minimal, reproducible OpenSeesPy models that demonstrate specific numerical and modeling issues in OpenSees, together with verified workarounds and C++ root-cause explanations.

---

## Chained Multi-Point Constraints (`equalDOF` / `rigidLink`) & Node Numbering ([OpenSees#1443](https://github.com/OpenSees/OpenSees/issues/1443))

Files:
- `ED_Node_Numbering_Problem_1D.py`
- `ED_Node_Numbering_Problem_2D.py`
- `ED_Node_Numbering_Problem_3D.py`
- `ElCentro.txt`

### Why the Issue Happens in OpenSees C++

In these three examples, multi-point (MP) constraints are **chained** across two levels (`node2 -> node3 -> node4` and `node2 -> node5 -> node6`), so `node3` and `node5` are simultaneously **constrained (secondary)** in one MP constraint and **retained (primary)** in another.

When using `ops.constraints("Transformation")`:
1. `TransformationConstraintHandler::handle()` (`SRC/analysis/handler/TransformationConstraintHandler.cpp`) iterates nodes in **ascending tag order** (`MapOfTaggedObjects` = `std::map<int, TaggedObject*>`), creating a `TransformationDOF_Group` for each constrained node whose retained equation slots are initialized to **`-1`** (`TransformationDOF_Group.cpp:117-120`).
2. `TransformationConstraintHandler::doneNumberingDOF()` makes a **single pass** in ascending node-tag order calling `doneID()`, which copies `otherID = retainedGroup->getID()` into the constrained node's `modID` (`TransformationDOF_Group.cpp:939-950`).
3. If a secondary node in a chain has a **smaller tag** than its intermediate primary node, its `doneID()` runs *before* the primary node has been updated from `-1`, so it permanently copies **`-1`** and is never revisited. OpenSees silently skips DOFs with `ID == -1` during matrix assembly, dropping that node's mass:

| Numbering Variant | Chained Tags | Dropped Mass | Remaining Mass | Analytical $T_1 = 0.5620\sqrt{M/18}$ | Observed under `Transformation` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `simple` | `2 < 3 < 4`, `2 < 5 < 6` | `0 t` | `18 t` | `0.5620 s` | `0.5620 s` *(coincidence!)* |
| `problematicV1` | `tag(node6)=4 < tag(node5)=5` | `node6` (`8 t`) | `10 t` | `0.4189 s` | `0.4189 s` |
| `problematicV2` | `tag(node4)=5 < tag(node3)=6` | `node4` (`4 t`) | `14 t` | `0.4956 s` | `0.4956 s` |
| `problematicV3` | both reversed | `node4 + node6` (`12 t`) | `6 t` | `0.3245 s` | `0.3245 s` |

---

### How to Fix It

#### Option A — Avoid chaining (Star Topology, works with `Transformation`)
Whenever possible, connect every constrained node directly to the single root primary node (`node2 -> node3, node4, node5, node6` — see `constraints = "equalDOF_star"` or `"rigidLink_star"` in the scripts).

#### Option B — When chained MP constraints are unavoidable (`ops.constraints("Auto")`)
Use `ops.constraints("Auto")` (handles SP constraints via `Transformation` and MP constraints via auto-scaled `PenaltyMP_FE`), following **three essential rules**:

1. **Set `ops.constraints("Auto", ...)` *before* `ops.eigen()`** (after `ops.wipeAnalysis()`).  
   Calling `ops.eigen()` before setting `Auto` causes OpenSees to fall back to `Transformation`, producing the wrong period and eigenvectors — which `ops.modalDampingQ()` then carries into the transient analysis.
2. **Never combine `Auto` (or `Penalty`) with `ops.eigen("-fullGenLapack", ...)`!**  
   `PenaltyMP_FE::getTangent()` ignores the `EigenIntegrator` mass flag and returns $\alpha C^T C$ during both `formK()` and `formM()`. As a result, `-fullGenLapack` outputs spurious penalty modes at $\lambda = \alpha/\alpha \approx 1.0$ ($T = 2\pi \approx 6.2832\text{ s}$, one per MP constraint) ahead of the true structural mode, and `-symmBandLapack` fails. Always use the default **`ops.eigen(num_modes)`** (`-genBandArpack`).
3. **Check penalty scaling (`-autoPenalty`):**  
   By default, `Auto` sets $P = 10^{\text{round}(\log_{10} K_{\text{avg}}) + 3}$ (`oom = 3.0`). This is already accurate on 2D/3D models, while `-autoPenalty 6.0` eliminates the small penalty flexibility on soft 1D models as well:

```python
ops.wipeAnalysis()
ops.constraints("Auto", "-autoPenalty", 6.0)  # set BEFORE eigen()
lam = ops.eigen(num_modes)                    # use default (-genBandArpack), NOT -fullGenLapack
```

---

### Verified Results (`ops.constraints("Auto")` + `ops.eigen(num_modes)`)

Reference (`simple` + `Transformation`): $T_1 = 0.561985\text{ s}$, $\max|u| = 99.8225\text{ mm}$, $\max|V_b| = 224.6006\text{ kN}$ (El Centro, `Uniform` excitation).  
All four numbering variants (`simple`, `problematicV1`, `problematicV2`, `problematicV3`) with both `equalDOF` and `rigidLink` produce **identical** results:

| Model | `Auto` Setting | $T_1$ [s] (all 4 variants) | $T_1$ Error | Max $\Delta u$ | Base Shear Error |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1D** (`Uniform`) | default (`oom = 3.0`) | `0.562407` | `0.0750%` | `1.76 mm` (`1.76%`) | `1.76%` |
| **1D** (`Uniform`) | `-autoPenalty 6.0` | `0.561986` | `0.0001%` | `0.0018 mm` (`0.0018%`) | `0.0018%` |
| **1D** (`MultipleSupport`) | `-autoPenalty 6.0` | `0.561986` | `0.0001%` | `0.0018 mm` | `0.0018%` |
| **2D** (`Uniform`) | default (`oom = 3.0`) | `0.561987` | `0.0003%` | `0.0076 mm` (`0.0076%`) | `0.0076%` |
| **2D** (`Uniform`) | `-autoPenalty 6.0` | `0.561985` | **`0.0000%`** | **`0.0000 mm`** | **`0.0000%`** |
| **3D** (`Uniform`) | default (`oom = 3.0`) | `0.561985` | **`0.0000%`** | `0.0001 mm` (`0.0001%`) | `0.0001%` |
| **3D** (`Uniform`) | `-autoPenalty 6.0` | `0.561985` | **`0.0000%`** | **`0.0000 mm`** | **`0.0000%`** |
