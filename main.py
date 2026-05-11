import cv2
import warnings
warnings.filterwarnings("ignore")
from numba import cuda
import numpy as np
import matplotlib.pyplot as plt

#The lsdct function is used for phase unwrapping
def lsdct(phi):
    m = np.size(phi,0)
    n = np.size(phi,1)
    phidx = np.zeros((m, n))
    phidy = np.zeros((m, n))
    phidx[0: m - 1,:]=phi[1: m,:]-phi[0: m - 1,:]
    phidx = phidx - np.pi * np.matrix.round(phidx / np.pi)
    phidy[:,0:n-1] = phi[:,1:n] - phi[:,0:n-1]
    phidy = phidy - np.pi * np.matrix.round(phidy / np.pi)
    lou = np.zeros((m, n))
    loudx = np.zeros((m, n))
    loudy = np.zeros((m, n))
    loudx[1: m,:] = phidx[1: m,:] - phidx[0: m - 1,:]
    loudy[:,1:n]= phidy[:, 1:n] - phidy[:, 0:n - 1]
    lou=loudx+loudy
    lou[0, 0] = phidx[0, 0] + phidy[0, 0]
    lou[0,1:n]=phidx[0,1:n]+phidy[0,1:n]-phidy[0,0:n-1]
    lou[1: m, 0]=phidx[1: m, 0]+phidy[1: m, 0]-phidx[0: m - 1, 0]
    eps = 2.2204e-16
    PP = cv2.dct(lou)+eps
    PH = np.zeros((m, n))
    for ii in range(0, m):
        for jj in range(0, n):
              k1 = 2 * np.cos((ii) * np.pi / m)
              k2 = 2 * np.cos((jj) * np.pi / n)
              PH[ii, jj] = PP[ii, jj] / (k1 + k2 - 4+eps)
    PH[0, 0] = PP[0, 0]
    Y=cv2.idct(PH)
    return(Y)



@cuda.jit
def aaa(f, lambda_val, output):
    m, n = cuda.grid(2)
    M, N = f.shape

    if m < M and n < N:
        output[m, n] = output[m, n] - f[m, n] / lambda_val


#This function computes the divergence
@cuda.jit
def matrix_divergence(input_matrix, lambda_val, output):
    m, n = cuda.grid(2)
    M, N, C = input_matrix.shape

    if m < M and n < N:
        for c in range(C):
            if c == 0:
                if m == 0:
                    output[m, n] = input_matrix[m, n, c]
                elif m < M - 1:
                    output[m, n] = input_matrix[m, n, c] - input_matrix[m - 1, n, c]
                else:
                    output[m, n] = -input_matrix[m - 1, n, c]

            if c == 1:
                if n == 0:
                    output[m, n] += input_matrix[m, n, c]
                elif n < N - 1:
                    output[m, n] += input_matrix[m, n, c] - input_matrix[m, n - 1, c]
                else:
                    output[m, n] -= input_matrix[m, n - 1, c]

    if m < M and n < N:
        if lambda_val != 0:
            output[m, n] *= lambda_val


#This function computes the gradient
@cuda.jit
def matrix_gradient(input_matrix, output):
    i, j = cuda.grid(2)
    if i < input_matrix.shape[0] - 1 and j < input_matrix.shape[1]:
        output[i, j, 0] = input_matrix[i + 1, j] - input_matrix[i, j]

    if i < input_matrix.shape[0] and j < input_matrix.shape[1] - 1:
        output[i, j, 1] = input_matrix[i, j + 1] - input_matrix[i, j]

# Update dual variable p in Chambolle projection
# Used for TV-G model optimization
@cuda.jit
def compute_p2(p1, matrix_gradient_vtemp, p2, tau):
    x, y = cuda.grid(2)
    if x < p2.shape[0] and y < p2.shape[1]:
        mod_temp = (matrix_gradient_vtemp[x, y, 0] ** 2 + matrix_gradient_vtemp[x, y, 1] ** 2) ** 0.5
        mod_temp = 1 + tau * mod_temp
        p2[x, y, 0] = (p1[x, y, 0] + matrix_gradient_vtemp[x, y, 0] * tau) / mod_temp
        p2[x, y, 1] = (p1[x, y, 1] + matrix_gradient_vtemp[x, y, 1] * tau) / mod_temp


# Chambolle projection for TV-G model
# Solves the dual formulation of total variation minimization
def chambolle_projection2(f, tau, lambda_val):

    M, N = f.shape


    threadsperblock = (16, 16)
    blockspergrid_x = (M + threadsperblock[0] - 1) // threadsperblock[0]
    blockspergrid_y = (N + threadsperblock[1] - 1) // threadsperblock[1]
    blockspergrid = (blockspergrid_x, blockspergrid_y)

    f_device = cuda.to_device(f)
    p = np.zeros((M, N, 2))
    p2 = cuda.to_device(p)
    temp1 = np.zeros((M, N), dtype=np.float64)
    matrix_divergence_vtemp = cuda.to_device(temp1)
    temp2 = np.zeros((M, N, 2), dtype=np.float64)
    matrix_gradient_vtemp = cuda.to_device(temp2)
    temp3 = np.zeros((M, N))
    mod_temp = cuda.to_device(temp3)
    cuda.synchronize()

    MAXN = 200
    for i in range(1, MAXN+1):
        p1 = cuda.to_device(p2)
        cuda.synchronize()

        matrix_divergence[blockspergrid, threadsperblock](p1, 0, matrix_divergence_vtemp)

        aaa[blockspergrid, threadsperblock](f_device, lambda_val, matrix_divergence_vtemp)

        matrix_gradient[blockspergrid, threadsperblock](matrix_divergence_vtemp, matrix_gradient_vtemp)

        compute_p2[blockspergrid, threadsperblock](p1, matrix_gradient_vtemp, p2, tau)


    matrix_divergence[blockspergrid, threadsperblock](p2, lambda_val, matrix_divergence_vtemp)
    return matrix_divergence_vtemp.copy_to_host()


#------------------------------------------------------------------------------
# TV-G variational image decomposition
# Input: denoised hologram
# Output: u (structure/zero-order), v (texture/fringe component)
#------------------------------------------------------------------------------
def tv(image, epsilon):
    M, N= image.shape
    f = image[:, :].astype(np.float64)
    u2 = np.zeros((M, N))
    v2 = np.zeros((M, N))
    iteration = 0
    error = 2 * epsilon
    lambda_val = 1.0
    mu = 200.0
    tau = 0.125

    while error > epsilon:
        u1 = u2.copy()
        v1 = v2.copy()
        v2 = chambolle_projection2(f - u1, tau, mu)
        u2 = f - v2 - chambolle_projection2(f - v2, tau, lambda_val)
        iteration += 1
        error = max(np.linalg.norm(u2 - u1, 1), np.linalg.norm(v2 - v1, 1))
    return u2, v2



def make_kernel(f):
    kernel = np.zeros((2 * f + 1, 2 * f + 1), dtype=np.float64)

    for d in range(1, f + 1):
        value = 1.0 / (2 * d + 1) ** 2
        for i in range(-d, d + 1):
            for j in range(-d, d + 1):
                kernel[f - i, f - j] += value

    kernel = kernel / f
    return kernel

#------------------------------------------------------------------------------
# Non-Local Means (NLM) denoising
# Used to remove noise before TV-G decomposition
#------------------------------------------------------------------------------
def NLmeans(input_img, t, f, h):


    input_img = input_img.astype(np.float64)
    m, n = input_img.shape

    output = np.zeros((m, n), dtype=np.float64)

    pad_size = f + t
    input2 = np.pad(input_img,
                    pad_width=pad_size,
                    mode='symmetric')


    kernel = make_kernel(f)
    kernel = kernel / np.sum(kernel)

    for i in range(m):
        for j in range(n):


            i1 = i + pad_size
            j1 = j + pad_size


            W1 = input2[i1 - f:i1 + f + 1,
                        j1 - f:j1 + f + 1]

            wmax = 0.0
            average = 0.0
            sweight = 0.0

            rmin = i1 - t
            rmax = i1 + t
            smin = j1 - t
            smax = j1 + t


            for r in range(rmin, rmax + 1):
                for s in range(smin, smax + 1):

                    if r == i1 and s == j1:
                        continue


                    W2 = input2[r - f:r + f + 1,
                                s - f:s + f + 1]


                    d = np.sum(kernel * (W1 - W2) ** 2)


                    w = np.exp(-d / (h ** 2))

                    if w > wmax:
                        wmax = w

                    sweight += w
                    average += w * input2[r, s]


            average += wmax * input2[i1, j1]
            sweight += wmax

            if sweight > 0:
                output[i, j] = average / sweight
            else:
                output[i, j] = input_img[i, j]

    return output

#------------------------------------------------------------------------------
# Main pipeline: TV-G-NLM zero-order suppression + phase reconstruction
# Step 1: Load noisy hologram
# Step 2: NLM denoising
# Step 3: TV-G decompose → texture part (fringe)
# Step 4: FFT + bandpass filter → extract +1 order
# Step 5: Phase extraction + lsdct unwrapping
#------------------------------------------------------------------------------
def main():

    # 1. Read the simulated holograms generated with phase noise
    IN1 = np.load('IN1.npy')#noisy sample
    IN2 = np.load('IN2.npy')

    plt.figure()
    plt.title('noisy sample')
    plt.imshow(IN1, cmap='gray')
    plt.show()



    # 2. NL-means
    # print("Performing NL-means denoising...")
    # I1 = NLmeans(IN1, t=2, f=1, h=9)
    # I2 = NLmeans(IN2, t=2, f=1, h=9)

    I1 = np.load('I1.npy')#denoised sample
    I2 = np.load('I2.npy')
    plt.figure()
    plt.title('denoised sample')
    plt.imshow(I1, cmap='gray')
    plt.show()

    a=IN1-I1
    plt.figure()
    plt.title('noise')
    plt.imshow(a, cmap='gray')
    plt.show()



    # 3. TV-G
    print("Performing TV ...")
    u_result1, v_result1 = tv(I1, epsilon=0.005)
    u_result2, v_result2 = tv(I2, epsilon=0.005)
    plt.figure()
    plt.title('texture part')
    plt.imshow(v_result1, cmap='gray')
    plt.show()



    ai1 = np.fft.fft2(v_result1)
    spectrumi1 = np.fft.fftshift(ai1)

    ai2 = np.fft.fft2(v_result2)
    spectrumi2 = np.fft.fftshift(ai2)

    DD = 15
    BPF1 = np.zeros((256, 256), dtype=np.uint8)
    for x_idx in range(256):
        for y_idx in range(256):
            if (x_idx - 129) ** 2 + (y_idx - 159) ** 2 <= DD ** 2:
                BPF1[x_idx, y_idx] = 1



    c12 = spectrumi1 * BPF1
    c11 = spectrumi2 * BPF1
    tempy2 = np.fft.fftshift(c12)
    image2 = np.fft.ifft2(tempy2)
    tempy1 = np.fft.fftshift(c11)
    image1 = np.fft.ifft2(tempy1)
    j = image2 / image1
    phasereal = np.real(j)
    phaseim = np.imag(j)
    phase = -np.arctan2(phasereal, phaseim)
    phase = phase[0:256, 0:256]


    # 4. unwrapped phase
    pa = np.load('pa.npy')#used for error correction by all comparative methods
    unwrappedphase = lsdct(phase)+pa

    # 显示解包裹相位
    plt.figure()
    im = plt.imshow(unwrappedphase, cmap='jet')
    plt.colorbar(im)
    plt.axis('off')
    plt.tight_layout()
    plt.show()


    ph1 = np.load('ph1.npy')#noisy phase
    plt.figure()
    im = plt.imshow(ph1, cmap='jet')
    plt.colorbar(im)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    print("Processing finished!")

if __name__ == "__main__":
    main()