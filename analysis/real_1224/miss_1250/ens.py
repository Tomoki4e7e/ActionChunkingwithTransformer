"""12.5 cm runs first so that the camera reference is 12.5cm_01; then the others."""
D=[f'm4r2_trial_12.5cm_{i:02d}' for i in range(1,11)]; E=[f'{a}avg_12.5cm_{i:02d}' for a in('old','new') for i in range(1,5)]
ORDER=D+E+[f'{a}avg_7.5cm_{i:02d}' for a in('old','new') for i in(1,2)]+[f'm4r2_trial_{c}cm_{i:02d}' for c in('5','10','15') for i in range(1,11)]+[f'm4r2_trial_7.5cm_{i}' for i in range(1,11)]
