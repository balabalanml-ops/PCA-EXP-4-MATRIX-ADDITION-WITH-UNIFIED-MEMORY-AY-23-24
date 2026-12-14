# PCA-EXP-4-MATRIX-ADDITION-WITH-UNIFIED-MEMORY AY 23-24
<h3>ENTER YOUR NAME</h3>Roshan N M
<h3>ENTER YOUR REGISTER NO</h3>212225040349
<h3>EX. NO</h3>4
<h3>DATE</h3>30-11-2026
<h1> <align=center> MATRIX ADDITION WITH UNIFIED MEMORY </h3>
  Refer to the program sumMatrixGPUManaged.cu. Would removing the memsets below affect performance? If you can, check performance with nvprof or nvvp.</h3>

## AIM:
To perform Matrix addition with unified memory and check its performance with nvprof.
## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler
## PROCEDURE:
1.	Setup Device and Properties
Initialize the CUDA device and get device properties.
2.	Set Matrix Size: Define the size of the matrix based on the command-line argument or default value.
Allocate Host Memory
3.	Allocate memory on the host for matrices A, B, hostRef, and gpuRef using cudaMallocManaged.
4.	Initialize Data on Host
5.	Generate random floating-point data for matrices A and B using the initialData function.
6.	Measure the time taken for initialization.
7.	Compute Matrix Sum on Host: Compute the matrix sum on the host using sumMatrixOnHost.
8.	Measure the time taken for matrix addition on the host.
9.	Invoke Kernel
10.	Define grid and block dimensions for the CUDA kernel launch.
11.	Warm-up the kernel with a dummy launch for unified memory page migration.
12.	Measure GPU Execution Time
13.	Launch the CUDA kernel to compute the matrix sum on the GPU.
14.	Measure the execution time on the GPU using cudaDeviceSynchronize and timing functions.
15.	Check for Kernel Errors
16.	Check for any errors that occurred during the kernel launch.
17.	Verify Results
18.	Compare the results obtained from the GPU computation with the results from the host to ensure correctness.
19.	Free Allocated Memory
20.	Free memory allocated on the device using cudaFree.
21.	Reset Device and Exit
22.	Reset the device using cudaDeviceReset and return from the main function.

## PROGRAM:
unifmem1
```
%%writefile unifmem1.cu
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <sys/time.h>
#include <math.h>

#ifndef _COMMON_H
#define _COMMON_H

#define CHECK(call) \
{ \
    const cudaError_t error = call; \
    if (error != cudaSuccess) \
    { \
        fprintf(stderr, "Error: %s:%d, ", __FILE__, __LINE__); \
        fprintf(stderr, "code: %d, reason: %s\n", error, \
                cudaGetErrorString(error)); \
        exit(1); \
    } \
}

inline double seconds()
{
    struct timeval tp;
    gettimeofday(&tp, NULL);
 return ((double)tp.tv_sec + (double)tp.tv_usec * 1.e-6);
}

#endif

void initialData(float *ip, const int size)
{
    for (int i = 0; i < size; i++)
    {
        ip[i] = (float)(rand() & 0xFF) / 10.0f;
    }
}

void sumMatrixOnHost(float *A, float *B, float *C,
                     const int nx, const int ny)
{
    for (int iy = 0; iy < ny; iy++)
    {
        for (int ix = 0; ix < nx; ix++)
        {
            int idx = iy * nx + ix;
            C[idx] = A[idx] + B[idx];
        }
    }
}
void checkResult(float *hostRef, float *gpuRef, const int N)
    iStart = seconds();

    sumMatrixOnHost(A, B, hostRef, nx, ny);

    iElaps = seconds() - iStart;

    printf("sumMatrix on host:\t %f sec\n", iElaps);

    // Configure kernel execution
    int dimx = 32;
    int dimy = 32;

    dim3 block(dimx, dimy);

    dim3 grid((nx + block.x - 1) / block.x,
              (ny + block.y - 1) / block.y);

    // Warm-up kernel
    sumMatrixGPU<<<grid, block>>>(A, B, gpuRef, nx, ny);

    CHECK(cudaDeviceSynchronize());

    // GPU matrix addition
    iStart = seconds();

    sumMatrixGPU<<<grid, block>>>(A, B, gpuRef, nx, ny);

    CHECK(cudaDeviceSynchronize());

    iElaps = seconds() - iStart;

    printf("sumMatrix on gpu :\t %f sec <<<(%d,%d), (%d,%d)>>> \n",
           iElaps, grid.x, grid.y, block.x, block.y);

    // Check kernel error
    CHECK(cudaGetLastError());

    // Verify results
    checkResult(hostRef, gpuRef, nxy);

    // Free unified memory
    CHECK(cudaFree(A));
    CHECK(cudaFree(B));
    CHECK(cudaFree(hostRef));
    CHECK(cudaFree(gpuRef));

    // Reset device
    CHECK(cudaDeviceReset());

    return 0;
}
```

## OUTPUT:
unifmem1

<img width="822" height="637" alt="image" src="https://github.com/user-attachments/assets/657a0d89-c341-416f-8ffa-a290d1330526" />
<img width="1037" height="585" alt="image" src="https://github.com/user-attachments/assets/6999e7d5-8f7b-4aad-9aa4-5970ad257d25" />

unifmem2

<img width="885" height="682" alt="image" src="https://github.com/user-attachments/assets/9c70ae8c-1c41-4d94-ad3c-527c6a350e3b" />
<img width="1027" height="591" alt="image" src="https://github.com/user-attachments/assets/f54e2546-52c5-4f51-b836-287b51c17eef" />


## RESULT:
Thus the program has been executed by using unified memory. It is observed that removing memset function has given more time.


