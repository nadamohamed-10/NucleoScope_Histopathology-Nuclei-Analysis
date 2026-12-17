
import numpy as np

from src.stage2_filtering.filtering import gaussian_kernel, convolve2d, gaussian_filter, median_filter

kernel = gaussian_kernel(3, 1)

print("Gaussian Kernel:")
print(kernel)
print("Kernel sum:", kernel.sum())

assert kernel.shape == (3, 3)
assert np.isclose(kernel.sum(), 1.0)

image = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
], dtype=np.uint8)

output = convolve2d(image, kernel)

print("\nConvolution Output:")
print(output)

assert output.shape == image.shape
assert output.dtype == np.float64

identity = np.array([
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 0]
], dtype=float)

identity_output = convolve2d(image, identity)

assert np.allclose(identity_output, image)

print("\nAll basic tests passed.")

from src.stage2_filtering.filtering import gaussian_filter

test_image = np.array([
    [0, 0, 0, 0, 0],
    [0, 0, 255, 0, 0],
    [0, 255, 255, 255, 0],
    [0, 0, 255, 0, 0],
    [0, 0, 0, 0, 0]
], dtype=np.uint8)

filtered_image = gaussian_filter(test_image, size=3, sigma=1.0)

assert filtered_image.shape == test_image.shape
assert filtered_image.dtype == np.float64
assert np.all(np.isfinite(filtered_image))
assert filtered_image.max() < test_image.max()

print("Gaussian filtering test passed.")
print("Original image shape:", test_image.shape)
print("Filtered image shape:", filtered_image.shape)


noisy_image = np.array([
    [10, 10, 10, 10, 10],
    [10, 10, 255, 10, 10],
    [10, 255, 10, 255, 10],
    [10, 10, 255, 10, 10],
    [10, 10, 10, 10, 10]
], dtype=np.uint8)

median_output = median_filter(noisy_image, size=3)

assert median_output.shape == noisy_image.shape
assert median_output.dtype == np.float64
assert np.all(np.isfinite(median_output))
assert median_output[2, 2] == 10

print("\nMedian filtering test passed.")
print("Median output:")
print(median_output)
print("\nAll filtering tests passed.")
