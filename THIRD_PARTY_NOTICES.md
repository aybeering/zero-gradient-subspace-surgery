# Third-Party Notices

This repository (`zero-gradient-subspace-surgery`) is distributed under the **GNU General Public License v2.0 or later (`GPL-2.0-or-later`)** because the neural network architecture under `src/bamboo/` and pretrained encoder checkpoint (`checkpoints/encoder/encoder.pt`) are derived from ByteDance BAMBOO. See [`LICENSE`](LICENSE) for the full license text.

## 1. BAMBOO (ByteDance AI Molecular Booster)

- **Upstream Repository**: <https://github.com/bytedance/bamboo>
- **Pinned Source Commit**: `386ac0f256ebd7fea2af83d04e0cf8a48e8ce1a9`
- **Upstream Checkpoint Used for Initialization**: `benchmark/paper.pt` (extracted encoder parameters in `checkpoints/encoder/encoder.pt`)
- **License**: GNU General Public License v2.0 or later (`GPL-2.0-or-later`)
- **Reference**:
  Gong, S., Zhang, Y., Mu, Z., Pu, Z., Wang, H., Yu, Z., Chen, M., Zheng, T., Wang, Z., Chen, L., Yang, Z., Wu, X., Shi, S., Gao, W., Yan, W., & Xiang, L. "A predictive machine learning force-field framework for liquid electrolyte development." *Nature Machine Intelligence* **7**, 543–552 (2025). DOI: `10.1038/s42256-025-01009-7`.
- **Derivative Modifications (`src/bamboo/`)**:
  - Ported the equivariant scalar/vector attention encoder equations to pure PyTorch (`nativeEncoder.py`) without `torch_runstats` or `torch_geometric` dependencies.
  - Coupled a 2D molecular graph branch (`graphCore.py`) with a dual-state (`neutral` vs. `Li+-complex`) contact-aware readout (`complexCore.py`, `bambooCore.py`, `responseModel.py`) for $\mathrm{LiPF_6}$-anchored $\Delta\Delta E$ prediction.

## 2. Scientific Python Dependencies

- **PyTorch (`torch`)**: BSD-3-Clause — <https://pytorch.org/>
- **RDKit (`rdkit`)**: BSD-3-Clause — <https://www.rdkit.org/>
- **NumPy (`numpy`)**: BSD-3-Clause — <https://numpy.org/>
- **SciPy (`scipy`)**: BSD-3-Clause — <https://scipy.org/>
- **pandas (`pandas`)**: BSD-3-Clause — <https://pandas.pydata.org/>
- **scikit-learn (`scikit-learn`)**: BSD-3-Clause — <https://scikit-learn.org/>
- **Matplotlib (`matplotlib`)**: PSF-based / Matplotlib License — <https://matplotlib.org/>
