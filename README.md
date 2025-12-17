Neural-CATH Project Experimental Summary Report: Hierarchical Discrete Representation Learning for Protein Structures

1. Project Overview and Core Objectives
Neural-CATH aims to build an autoencoder framework capable of transforming protein 3D geometric structures into "hierarchical discrete codes". Its core goal is to bridge the gap between continuous protein geometric space and discrete biological semantics (such as the CATH classification system).

Scientific Value: Through residual quantization (RQ) mechanism, decouple the representation of global topological folding patterns (C/A level) and local conformational details (T/H level).

Technical Approach: Adopt SE(3) equivariant graph neural networks (EGNN/GCPNet) as encoder, combine with finite scalar quantization (FSQ) for structure "symbolization", and utilize a powerful decoder to reconstruct structures.

2. Core Architecture Implementation
The project codebase has undergone multiple iterations, ultimately forming a highly stable architecture that complies with physical constraints:

Data Engine: Implemented a pipeline for automatic screening, downloading, and preprocessing PDB files into CA atom coordinate matrices, supporting coordinate centralization and scaling (0.1x) to adapt to neural networks.

Encoding and Quantization: Use equivariant models to extract geometric features, squeeze continuous vectors onto discrete grids through FSQ (Finite Scalar Quantization).

Geometric Decoding Head (Structure Head): Introduce 6D rotation and translation representation. Instead of directly regressing coordinates, build rotation matrices through Gram-Schmidt orthogonalization to ensure the physical rigidity of protein backbones.

1D-CNN Structure Refiner: For chain breakage issues, deploy convolutional repair layers to correct atom positions using local sequence context.

3. Experimental Process and Key Findings
Phase One: Initial Exploration and Stability Debugging (Sample Size: 56)

Phenomenon: Model frequently encountered SVD/Kabsch backpropagation NaN errors, coordinate explosion or collapse. Findings and Solutions:

Numerical Stability: Added diagonal jitter and exception fallback mechanisms in Kabsch alignment to resolve NaN.

Scale Conflict: Discovered scale mismatch between model output habits and normalized data. Unified coordinate scaling to 0.1x and adjusted decoder head scale to resolve.

Phase Two: Curriculum Learning Strategy Validation (Sample Size: 56)

Experiment: Compare "direct training" vs. "curriculum learning". Strategy:

Phase 1 (Warmup): Train only Bond Loss, force atoms to connect hand-in-hand into lines.

Phase 2 (Refine): Add Distance Loss and Aligned MSE to train folding shapes. Finding: Curriculum learning successfully evolved the model from "stars all over the sky" state to stable "linear molecule" state, avoiding initial training collapse.

Phase Three: Large-scale Data Expansion (Sample Size: 828)

Operation: Wrote expand_dataset.py to bypass official SSL verification, automatically collect 800+ samples evenly by CATH category. Experimental Results:

Training Status: Model extremely stable, Loss steady, VRAM usage about 10GB (NVIDIA L20).

Core Bottleneck: RMSD stuck around 15-19 Å, trapped in "mean globule trap".

FSQ Performance: FSQ_Std indicator low (<0.1), showing obvious "codebook collapse" signs.

4. Key Scientific Discoveries and Technical Insights
Mean Globule Trap: When data volume is insufficient or weights are inappropriate, the model chooses the "slacking" path, mapping all different proteins to the same discrete token, causing the decoder to only draw a mathematical average sphere, RMSD stagnating around 15Å.

Discretization Challenge: FSQ's activity directly determines representation capability. 56 samples cannot activate the codebook, while 800 samples still prone to collapse without auxiliary semantic loss.

Geometric Constraint Balance: Too strong Bond Loss constraints, although ensuring chain integrity, may limit the model's ability to explore large folding spaces.

Importance of Physical Intuition: Introducing 6D rotation representation and loss function clamping (Clamp) is key to preventing gradient explosion and giving the model "geometric common sense".