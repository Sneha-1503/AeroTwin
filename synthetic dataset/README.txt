AeroTwin compatible synthetic 3D transient heat equation dataset

MAIN FILE: temperature_data.csv (5000 rows)
Columns: x,y,z in [0,1] (normalized spatial position); t in [0,10] (normalized time); temperature in degrees Celsius; split: train/validation/test (4000/500/500).

SECOND FILE: mock_sensor_readings.csv (150 sampled rows from the training split).

DATA MODEL: T(x,y,z,t) = 300 + 100 * exp(-3*pi^2*alpha*t) * sin(pi*x)*sin(pi*y)*sin(pi*z), alpha=0.05 (normalized length^2/time).
Boundary: T=300 on all six cube faces. Initial condition: T(x,y,z,0)=300+100*sin(pi*x)*sin(pi*y)*sin(pi*z).
Governing PDE: dT/dt = alpha*(d2T/dx2+d2T/dy2+d2T/dz2).
This is an exact synthetic solution to the uniform isotropic heat equation, NOT measured turbine-blade data.
Suitable for Week 1 supervised PyTorch modeling and Week 2 PINN PDE residual tests. Week 3 inverse thermal diffusivity can use these readings if boundary/initial conditions and the scale are known, but conductivity k needs separately chosen density and heat capacity (k=alpha*rho*cp).
For train_model.py from the guide: select x,y,z,t as inputs and temperature as label; scale t by /10 and (temperature - 300)/100 if following the sample training code. This dataset includes a split column: use it rather than randomly mixing when evaluating.
