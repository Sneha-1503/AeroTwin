# AeroTwin — Week 1 Progress Report

**Project:** AeroTwin: Physics-Informed Neural Networks (PINNs)

**Domain:** Scientific Machine Learning and Industrial Digital Twins

**Reporting Period:** Week 1

**Status:** Foundational development completed; final documentation and integration checks in progress.

## 1. Weekly Objective

The primary objective of Week 1 was to establish the mathematical, machine learning and visualization foundations required for the AeroTwin digital twin project.

The work focused on mathematical modeling of heat transfer, development of a basic PyTorch neural network, and creation of an interactive three-dimensional turbine-blade visualization.

## 2. Work Completed

### Task 1: Mathematical Modeling

- Studied the three-dimensional transient heat equation.
- Identified temperature, spatial coordinates, time and thermal diffusivity as important variables.
- Used an analytical heat-equation solution to support initial experimentation.

### Task 2: Dataset Preparation

- Prepared a synthetic heat-transfer dataset containing 5,000 observations.
- Used four input variables: x, y, z and t.
- Used temperature as the prediction target.
- Loaded and validated the dataset using Python and Pandas.

### Task 3: Neural Network Development

- Built a fully connected neural network using PyTorch.
- Implemented a 4-input, 3-hidden-layer, 1-output architecture.
- Used Tanh activation functions.
- Verified successful forward predictions.

### Task 4: Model Training and Optimization

- Trained the baseline neural network.
- Evaluated model performance using MAE and RMSE.
- Analyzed prediction errors in high-temperature regions.
- Implemented balanced sampling, mini-batch training, learning-rate scheduling and early stopping.
- Saved trained model checkpoints and prediction results.

### Task 5: 3D Visualization Development

- Configured a React and Vite frontend.
- Integrated Three.js, React Three Fiber and Drei.
- Developed a basic three-dimensional blade-like mesh.
- Implemented a dark-themed visualization interface with orbit controls.

## 3. Model Evaluation

| Evaluation Metric | Result |
|---|---|
| Baseline MAE | 1.605°C |
| Improved MAE | 0.283°C |
| Improved RMSE | 0.650°C |
| MAE Reduction | Approximately 82.4% |

The improved model demonstrated substantially better temperature predictions on the synthetic evaluation data.

Training and validation losses decreased during optimization, while the actual-versus-predicted results showed stronger agreement with the reference temperatures.

## 4. Challenges Encountered

**Initial model accuracy:** The baseline model underestimated temperatures in some higher-temperature regions.

**Resolution:** Introduced balanced sampling, improved optimization and validation-based checkpoint selection.

**Development environment:** Encountered PowerShell execution-policy restrictions while configuring npm.

**Resolution:** Used the Windows `npm.cmd` executable to continue frontend development.

**Dataset accessibility:** Encountered a file-location issue while loading the temperature dataset.

**Resolution:** Organized the dataset inside the backend project directory and verified access through Pandas.

## 5. Deliverables Produced

- Synthetic temperature dataset in CSV format
- PyTorch neural network implementation
- Baseline and improved training scripts
- Saved model checkpoints
- Prediction results in CSV format
- Training and validation loss graphs
- Actual-versus-predicted temperature graphs
- React-based 3D visualization prototype

## 6. Limitations

The Week 1 model uses supervised learning and does not yet enforce the governing heat equation through its loss function.

The dataset is synthetically generated, and the 3D visualization currently uses simplified blade geometry.

These limitations define the scope of the next development stage.

## 7. Plan for Week 2

- Integrate the DeepXDE framework.
- Implement PDE-based loss functions.
- Calculate spatial and temporal derivatives using PyTorch autograd.
- Generate collocation points.
- Train a physics-informed temperature prediction model.
- Begin visualizing PINN predictions on the 3D blade mesh.

## 8. Conclusion

Week 1 successfully established the foundational machine learning and visualization components for AeroTwin.

The improved temperature prediction model achieved an MAE of 0.283°C and RMSE of 0.650°C on synthetic data, representing a substantial improvement over the initial baseline.

The project is now positioned to move toward physics-informed training and interactive thermal visualization in Week 2.