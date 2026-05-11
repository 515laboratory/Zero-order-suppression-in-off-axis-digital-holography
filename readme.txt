A demo code for "Zero-order suppression in off-axis digital holography combining optimized non-local
means filtering and a variational image decomposition model" 

Email address：baihongyi08@hlju.edu.cn

by：Aoqun Liu, Hongyi Bai, Laijun Sun, Jia Chen, Suyi Men and Zhe Li. Applied Optics, 65(6), 1723-1735.

If you use/adapt our code in your work (either as a stand-alone tool or as a component of any algorithm), you need to appropriately cite our paper.

This code is for academic purpose only. Not for commercial/industrial activities.

Note"
The runtimes reported in the paper are from a lab computer implementation. This code is intended to facilitate understanding of the algorithm. This code has not been optimized and its speed is not representative.”

***********************************************************************************************************
***********************************************************************************************************
Test data:

IN1.npy / IN2.npy: noisy hologram
I1.npy / I2.npy: denoised hologram
pa.npy: used for error correction by all comparative methods
ph0.npy: original phase
ph1.npy: obtained by the proposed algorithm

***********************************************************************************************************
***********************************************************************************************************
Usage:

main.py: the main function. Zero-order term reduction experiments are performed using the main.py program to simulate the method proposed in this paper.
